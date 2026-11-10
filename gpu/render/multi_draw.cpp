// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/multi_draw.h"

#include <algorithm>
#include <cstring>

#include "bbport_toggles.h"
#include "render/bindless.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan {

namespace {

void ExecuteMultiDrawHeader(vk::CommandBuffer cmdbuf, const MultiDrawHeader& hdr) {
    if (hdr.count == 1) {
        if (hdr.is_indexed) {
            const auto& d = hdr.first_indexed;
            cmdbuf.drawIndexed(d.indexCount, hdr.instance_count, d.firstIndex, d.vertexOffset,
                               hdr.first_instance);
        } else {
            const auto& d = hdr.first_direct;
            cmdbuf.draw(d.vertexCount, hdr.instance_count, d.firstVertex, hdr.first_instance);
        }
        return;
    }
    const auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
    if (hdr.is_indexed) {
        dispatch.vkCmdDrawMultiIndexedEXT(VkCommandBuffer(cmdbuf), hdr.count, hdr.indexed_ptr,
                                          hdr.instance_count, hdr.first_instance,
                                          u32(sizeof(VkMultiDrawIndexedInfoEXT)), nullptr);
    } else {
        dispatch.vkCmdDrawMultiEXT(VkCommandBuffer(cmdbuf), hdr.count, hdr.direct_ptr,
                                   hdr.instance_count, hdr.first_instance,
                                   u32(sizeof(VkMultiDrawInfoEXT)));
    }
}

bool ExtractSet0Slot(const vk::WriteDescriptorSet& w, MultiDrawState::Set0Slot& slot) {
    if (w.descriptorCount != 1 || w.pTexelBufferView != nullptr) {
        return false;
    }
    slot.dst_binding = w.dstBinding;
    slot.dst_array_element = w.dstArrayElement;
    slot.type = w.descriptorType;
    if (w.pBufferInfo != nullptr &&
        (w.descriptorType == vk::DescriptorType::eStorageBuffer ||
         w.descriptorType == vk::DescriptorType::eUniformBuffer)) {
        slot.is_buffer = true;
        slot.buffer = VkBuffer(w.pBufferInfo->buffer);
        slot.offset = w.pBufferInfo->offset;
        slot.range = w.pBufferInfo->range;
        slot.sampler = VK_NULL_HANDLE;
        slot.view = VK_NULL_HANDLE;
        slot.image_layout = vk::ImageLayout::eUndefined;
        return true;
    }
    if (w.pImageInfo != nullptr &&
        (w.descriptorType == vk::DescriptorType::eSampledImage ||
         w.descriptorType == vk::DescriptorType::eSampler ||
         w.descriptorType == vk::DescriptorType::eStorageImage ||
         w.descriptorType == vk::DescriptorType::eCombinedImageSampler)) {
        slot.is_buffer = false;
        slot.buffer = VK_NULL_HANDLE;
        slot.offset = 0;
        slot.range = 0;
        slot.sampler = VkSampler(w.pImageInfo->sampler);
        slot.view = VkImageView(w.pImageInfo->imageView);
        slot.image_layout = w.pImageInfo->imageLayout;
        return true;
    }
    return false;
}

bool SameSet0Slot(const MultiDrawState::Set0Slot& a, const MultiDrawState::Set0Slot& b) noexcept {
    if (a.dst_binding != b.dst_binding || a.dst_array_element != b.dst_array_element ||
        a.type != b.type || a.is_buffer != b.is_buffer) {
        return false;
    }
    if (a.is_buffer) {
        return a.buffer == b.buffer && a.offset == b.offset && a.range == b.range;
    }
    return a.sampler == b.sampler && a.view == b.view && a.image_layout == b.image_layout;
}

} // namespace

bool CmdDedupEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_CMD_DEDUP");
    return enabled;
}

bool IndexRebaseEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_INDEX_REBASE");
    return enabled;
}

bool MultiDrawRecordResources(Scheduler& scheduler, const Pipeline& pipeline,
                              bool uses_push_descriptors,
                              const Pipeline::DescriptorWrites& writes,
                              const Shader::PushData& push,
                              const Shader::AbiV2::ModPushData* mod_push_ptr,
                              const Shader::AbiV2::BindlessPushData* bindless_push_ptr,
                              bool& skip_set0_writes) {
    skip_set0_writes = false;
    if (!CmdDedupEnabled()) {
        return false;
    }
    auto& state = scheduler.GetMultiDrawState();
    if (pipeline.IsCompute() || pipeline.UsesTable() || mod_push_ptr != nullptr) {
        state.push_pass_epoch = 0;
        state.set0_pass_epoch = 0;
        return false;
    }

    const u64 pass_ep = scheduler.PassEpoch();
    const vk::PipelineLayout layout = pipeline.GetLayout();
    const VkPipelineLayout vk_layout = VkPipelineLayout(layout);
    const vk::DescriptorSet bindless_set =
        pipeline.HasBindless() ? Bindless::Set() : vk::DescriptorSet{};
    const VkDescriptorSet vk_bindless_set = VkDescriptorSet(bindless_set);
    const bool has_bindless_push = (bindless_push_ptr != nullptr);

    struct CombinedPush {
        Shader::PushData base;
        Shader::AbiV2::BindlessPushData bindless;
    };
    static_assert(sizeof(CombinedPush) ==
                  Shader::AbiV2::BindlessPushOffset + sizeof(Shader::AbiV2::BindlessPushData));

    if (state.push_pass_epoch == pass_ep && state.push_layout == vk_layout &&
        state.push_has_bindless == has_bindless_push &&
        state.last_bindless_set == vk_bindless_set) {
        const bool same_base = (std::memcmp(&state.last_push, &push, sizeof(push)) == 0);
        const bool same_bindless =
            !has_bindless_push ||
            (std::memcmp(&state.last_bindless_push, bindless_push_ptr,
                         sizeof(*bindless_push_ptr)) == 0);
        if (same_base && same_bindless) {
            BbStats::dedup_push.fetch_add(1, std::memory_order_relaxed);
        } else if (!same_base && same_bindless) {
            state.last_push = push;
            scheduler.Record([layout, push](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, AllGraphicsStageBits, 0u, sizeof(push), &push);
            });
        } else if (same_base && !same_bindless) {
            const Shader::AbiV2::BindlessPushData bindless = *bindless_push_ptr;
            state.last_bindless_push = bindless;
            scheduler.Record([layout, bindless](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, AllGraphicsStageBits,
                                     Shader::AbiV2::BindlessPushOffset, sizeof(bindless),
                                     &bindless);
            });
        } else {
            state.last_push = push;
            state.last_bindless_push = *bindless_push_ptr;
            const CombinedPush combined{push, *bindless_push_ptr};
            scheduler.Record([layout, combined](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, AllGraphicsStageBits, 0u, sizeof(combined),
                                     &combined);
            });
        }
    } else {
        state.push_pass_epoch = pass_ep;
        state.push_layout = vk_layout;
        state.push_has_bindless = has_bindless_push;
        state.last_bindless_set = vk_bindless_set;
        state.last_push = push;
        if (has_bindless_push) {
            state.last_bindless_push = *bindless_push_ptr;
            const CombinedPush combined{push, *bindless_push_ptr};
            scheduler.Record([layout, combined, bindless_set](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, AllGraphicsStageBits, 0u, sizeof(combined),
                                     &combined);
                if (bindless_set) {
                    cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout,
                                              Shader::AbiV2::BindlessSet, bindless_set, {});
                }
            });
        } else {
            scheduler.Record([layout, push, bindless_set](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, AllGraphicsStageBits, 0u, sizeof(push), &push);
                if (bindless_set) {
                    cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout,
                                              Shader::AbiV2::BindlessSet, bindless_set, {});
                }
            });
        }
    }

    if (!uses_push_descriptors) {
        state.set0_pass_epoch = 0;
        return true;
    }
    if (writes.empty()) {
        if (state.set0_layout != vk_layout) {
            state.set0_pass_epoch = 0;
        }
        skip_set0_writes = true;
        return true;
    }
    static const bool dedup_set0 = bb_env_on("BB_DEDUP_SET0");
    if (!dedup_set0 || writes.size() > MultiDrawState::MaxDedupWrites) {
        state.set0_pass_epoch = 0;
        return true;
    }
    std::array<MultiDrawState::Set0Slot, MultiDrawState::MaxDedupWrites> cur_slots;
    for (size_t i = 0; i < writes.size(); ++i) {
        if (!ExtractSet0Slot(writes[i], cur_slots[i])) {
            state.set0_pass_epoch = 0;
            return true;
        }
    }
    if (state.set0_pass_epoch == pass_ep && state.set0_layout == vk_layout &&
        state.set0_count == writes.size()) {
        bool all_same = true;
        for (size_t i = 0; i < writes.size(); ++i) {
            if (!SameSet0Slot(state.set0_slots[i], cur_slots[i])) {
                all_same = false;
                break;
            }
        }
        if (all_same) {
            BbStats::dedup_set0.fetch_add(1, std::memory_order_relaxed);
            skip_set0_writes = true;
            return true;
        }
    }
    state.set0_pass_epoch = pass_ep;
    state.set0_layout = vk_layout;
    state.set0_count = u32(writes.size());
    for (size_t i = 0; i < writes.size(); ++i) {
        state.set0_slots[i] = cur_slots[i];
    }
    return true;
}

bool MultiDrawEmitVertexBuffers(
    Scheduler& scheduler, bool dynamic_input,
    std::span<const vk::VertexInputBindingDescription2EXT> bindings,
    std::span<const vk::VertexInputAttributeDescription2EXT> attributes,
    std::span<const vk::Buffer> buffers, std::span<const vk::DeviceSize> offsets,
    std::span<const vk::DeviceSize> sizes, std::span<const vk::DeviceSize> strides) {
    if (!CmdDedupEnabled()) {
        return false;
    }
    auto& state = scheduler.GetMultiDrawState();
    const u64 cb_ep = scheduler.CommandBufferEpoch();
    const u32 num_buffers = u32(buffers.size());

    bool need_vi = dynamic_input;
    if (dynamic_input) {
        if (state.vi_cb_epoch == cb_ep && state.vi_num_bindings == bindings.size() &&
            state.vi_num_attrs == attributes.size() &&
            (bindings.empty() ||
             std::memcmp(state.vi_bindings.data(), bindings.data(), bindings.size_bytes()) == 0) &&
            (attributes.empty() ||
             std::memcmp(state.vi_attrs.data(), attributes.data(), attributes.size_bytes()) == 0)) {
            need_vi = false;
            BbStats::dedup_vi.fetch_add(1, std::memory_order_relaxed);
        } else {
            state.vi_cb_epoch = cb_ep;
            state.vi_num_bindings = u32(bindings.size());
            state.vi_num_attrs = u32(attributes.size());
            if (!bindings.empty()) {
                std::memcpy(state.vi_bindings.data(), bindings.data(), bindings.size_bytes());
            }
            if (!attributes.empty()) {
                std::memcpy(state.vi_attrs.data(), attributes.data(), attributes.size_bytes());
            }
        }
    }

    bool need_vb = (num_buffers != 0);
    if (need_vb) {
        const bool same_vb =
            state.vb_cb_epoch == cb_ep && state.vb_dynamic == dynamic_input &&
            state.vb_count == num_buffers &&
            std::memcmp(state.vb_buffers.data(), buffers.data(), buffers.size_bytes()) == 0 &&
            std::memcmp(state.vb_offsets.data(), offsets.data(), offsets.size_bytes()) == 0 &&
            (dynamic_input ||
             (std::memcmp(state.vb_sizes.data(), sizes.data(), sizes.size_bytes()) == 0 &&
              std::memcmp(state.vb_strides.data(), strides.data(), strides.size_bytes()) == 0));
        if (same_vb) {
            need_vb = false;
            BbStats::dedup_vb.fetch_add(1, std::memory_order_relaxed);
        } else {
            state.vb_cb_epoch = cb_ep;
            state.vb_dynamic = dynamic_input;
            state.vb_count = num_buffers;
            std::memcpy(state.vb_buffers.data(), buffers.data(), buffers.size_bytes());
            std::memcpy(state.vb_offsets.data(), offsets.data(), offsets.size_bytes());
            if (!dynamic_input) {
                std::memcpy(state.vb_sizes.data(), sizes.data(), sizes.size_bytes());
                std::memcpy(state.vb_strides.data(), strides.data(), strides.size_bytes());
            }
        }
    }

    if (!need_vi && !need_vb) {
        return true;
    }

    size_t reserve_bytes = 128;
    if (need_vi) {
        reserve_bytes += bindings.size_bytes() + attributes.size_bytes();
    }
    if (need_vb) {
        reserve_bytes += num_buffers * (sizeof(vk::Buffer) + 3 * sizeof(vk::DeviceSize));
    }
    scheduler.ReserveRecordData(reserve_bytes);

    if (need_vi) {
        scheduler.Record([rec_bindings = scheduler.RecordData(bindings),
                          rec_attrs = scheduler.RecordData(attributes)](vk::CommandBuffer cmdbuf) {
            cmdbuf.setVertexInputEXT(rec_bindings, rec_attrs);
        });
    }
    if (!need_vb) {
        return true;
    }
    const auto rec_buffers = scheduler.RecordData(buffers);
    const auto rec_offsets = scheduler.RecordData(offsets);
    if (dynamic_input) {
        scheduler.Record([num_buffers, rec_buffers, rec_offsets](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindVertexBuffers(0, num_buffers, rec_buffers.data(), rec_offsets.data());
        });
        return true;
    }
    const auto rec_sizes = scheduler.RecordData(sizes);
    const auto rec_strides = scheduler.RecordData(strides);
    scheduler.Record(
        [num_buffers, rec_buffers, rec_offsets, rec_sizes, rec_strides](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindVertexBuffers2(0, num_buffers, rec_buffers.data(), rec_offsets.data(),
                                      rec_sizes.data(), rec_strides.data());
        });
    return true;
}

bool MultiDrawSkipIndexBuffer(Scheduler& scheduler, vk::Buffer handle, u64 offset,
                              vk::IndexType type) {
    if (!CmdDedupEnabled()) {
        return false;
    }
    auto& state = scheduler.GetMultiDrawState();
    const u64 cb_ep = scheduler.CommandBufferEpoch();
    const VkBuffer vk_handle = VkBuffer(handle);
    if (state.ib_cb_epoch == cb_ep && state.ib_handle == vk_handle && state.ib_offset == offset &&
        state.ib_type == type) {
        BbStats::dedup_ib.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    state.ib_cb_epoch = cb_ep;
    state.ib_handle = vk_handle;
    state.ib_offset = offset;
    state.ib_type = type;
    return false;
}

void MultiDrawEmitDraw(Scheduler& scheduler, const Instance& instance, const Pipeline* pipe,
                       bool is_indexed, u32 num_indices, u32 num_instances, u32 first_index,
                       u32 first_vertex, u32 first_instance) {
    auto& state = scheduler.GetMultiDrawState();
    const u64 pass_ep = scheduler.PassEpoch();
    const bool dedup = CmdDedupEnabled();
    const bool same_pipe = dedup && state.pipe_pass_epoch == pass_ep && state.last_pipe == pipe;
    if (same_pipe) {
        BbStats::dedup_pipe.fetch_add(1, std::memory_order_relaxed);
    } else {
        state.pipe_pass_epoch = pass_ep;
        state.last_pipe = pipe;
    }

    const bool can_multi =
        instance.IsMultiDrawSupported() && scheduler.IsRecordingDeferred() && dedup;

    if (same_pipe && can_multi && state.batch != nullptr &&
        state.batch_chunk_epoch == scheduler.ChunkEpoch() &&
        state.batch_last_cmd == scheduler.LastRecordedCommand() &&
        state.batch->is_indexed == is_indexed && state.batch->instance_count == num_instances &&
        state.batch->first_instance == first_instance) {
        MultiDrawHeader* hdr = state.batch;
        if (hdr->count == 1) {
            const u32 cap =
                std::min<u32>(MultiDrawHeader::MaxBatchDraws, instance.MaxMultiDrawCount());
            if (is_indexed) {
                auto* arr = static_cast<VkMultiDrawIndexedInfoEXT*>(
                    scheduler.TryAllocateCurrentChunk(cap * sizeof(VkMultiDrawIndexedInfoEXT),
                                                      alignof(VkMultiDrawIndexedInfoEXT)));
                if (arr != nullptr) {
                    arr[0] = hdr->first_indexed;
                    arr[1] = VkMultiDrawIndexedInfoEXT{first_index, num_indices, s32(first_vertex)};
                    hdr->indexed_ptr = arr;
                    hdr->capacity = cap;
                    hdr->count = 2;
                    BbStats::multi_draw_batches.fetch_add(1, std::memory_order_relaxed);
                    BbStats::multi_draw_merged.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            } else {
                auto* arr = static_cast<VkMultiDrawInfoEXT*>(scheduler.TryAllocateCurrentChunk(
                    cap * sizeof(VkMultiDrawInfoEXT), alignof(VkMultiDrawInfoEXT)));
                if (arr != nullptr) {
                    arr[0] = hdr->first_direct;
                    arr[1] = VkMultiDrawInfoEXT{first_vertex, num_indices};
                    hdr->direct_ptr = arr;
                    hdr->capacity = cap;
                    hdr->count = 2;
                    BbStats::multi_draw_batches.fetch_add(1, std::memory_order_relaxed);
                    BbStats::multi_draw_merged.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (hdr->count < hdr->capacity) {
            if (is_indexed) {
                hdr->indexed_ptr[hdr->count++] =
                    VkMultiDrawIndexedInfoEXT{first_index, num_indices, s32(first_vertex)};
            } else {
                hdr->direct_ptr[hdr->count++] = VkMultiDrawInfoEXT{first_vertex, num_indices};
            }
            BbStats::multi_draw_merged.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    if (can_multi) {
        auto* hdr = static_cast<MultiDrawHeader*>(
            scheduler.AllocateChunkBytes(sizeof(MultiDrawHeader), alignof(MultiDrawHeader), 128));
        if (hdr != nullptr) {
            hdr->count = 1;
            hdr->capacity = 1;
            hdr->instance_count = num_instances;
            hdr->first_instance = first_instance;
            hdr->is_indexed = is_indexed;
            if (is_indexed) {
                hdr->first_indexed =
                    VkMultiDrawIndexedInfoEXT{first_index, num_indices, s32(first_vertex)};
                hdr->indexed_ptr = &hdr->first_indexed;
            } else {
                hdr->first_direct = VkMultiDrawInfoEXT{first_vertex, num_indices};
                hdr->direct_ptr = &hdr->first_direct;
            }
            if (same_pipe) {
                scheduler.Record(
                    [hdr](vk::CommandBuffer cmdbuf) { ExecuteMultiDrawHeader(cmdbuf, *hdr); });
            } else {
                scheduler.Record([pipe, hdr](vk::CommandBuffer cmdbuf) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe->Handle());
                    ExecuteMultiDrawHeader(cmdbuf, *hdr);
                });
            }
            state.batch = hdr;
            state.batch_chunk_epoch = scheduler.ChunkEpoch();
            state.batch_last_cmd = scheduler.LastRecordedCommand();
            return;
        }
    }

    state.batch = nullptr;
    if (same_pipe) {
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            if (is_indexed) {
                cmdbuf.drawIndexed(num_indices, num_instances, first_index, s32(first_vertex),
                                   first_instance);
            } else {
                cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
            }
        });
    } else {
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe->Handle());
            if (is_indexed) {
                cmdbuf.drawIndexed(num_indices, num_instances, first_index, s32(first_vertex),
                                   first_instance);
            } else {
                cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
            }
        });
    }
}

} // namespace Vulkan
