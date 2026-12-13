// 2x GPU Optical-Flow Frame Generation (60 FPS -> 120 FPS) for SuperstarsRecomp.
// Architecture (Lossless-Scaling style 2-pass block optical flow + 1-frame buffered async half-frame presenter):
//   - Pass 1 (`framegen_flow.comp`): 8x8 RGB block matching at 1/8 resolution -> RGBA16F motion field (`g_flow`).
//   - Pass 2 (`framegen.comp`): 3x3 median-filtered motion field + occlusion-aware bidirectional warp -> `g_mid`.
//   - 3-slot GPU history ring (`g_hist[3]`) + dedicated high-priority `fg-presenter` thread at t = +8.33 ms so
//     mid-frames hit the display halfway between real frames with zero sleep on the game thread.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "nvn_vk.h"
#include "../platform.h"

namespace nx::nvn {

using namespace nx::vk;

namespace {

const uint32_t kFrameGenFlowSpv[] = {
#include "framegen_flow.comp.inc"
};
const uint32_t kFrameGenWarpSpv[] = {
#include "framegen.comp.inc"
};

std::atomic<bool> g_enabled{false};
VkDescriptorSetLayout g_flow_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_flow_layout = VK_NULL_HANDLE;
VkPipeline g_flow_pipe = VK_NULL_HANDLE;

VkDescriptorSetLayout g_warp_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_warp_layout = VK_NULL_HANDLE;
VkPipeline g_warp_pipe = VK_NULL_HANDLE;

VkSampler g_sampler = VK_NULL_HANDLE;
VkDescriptorPool g_pool = VK_NULL_HANDLE;
constexpr uint32_t kRing = 16;
VkDescriptorSet g_flow_sets[kRing] = {};
VkDescriptorSet g_warp_sets[kRing] = {};
uint32_t g_next = 0;

// 3-slot history ring prevents read/write hazards between real present (N-1), capture (N), and async mid (N-1 <-> N).
constexpr uint32_t kHistSlots = 3;
GpuImage g_hist[kHistSlots];
uint32_t g_hist_head = 0;   // index of the most recently captured frame (N)
uint32_t g_hist_count = 0;  // number of valid frames captured (0..3+)
GpuImage g_flow;            // 1/8-res RGBA16F motion vector field
GpuImage g_mid;             // full-res RGBA8 interpolated mid-frame
std::unordered_map<VkImage, VkImageView> g_unorm_views;
bool g_failed = false;

// Dedicated Vulkan command/sync resources for the async mid-frame presenter (completely independent of g_cb).
constexpr uint32_t kMidSlots = 2;
VkCommandPool g_mid_pool = VK_NULL_HANDLE;
VkCommandBuffer g_mid_cb[kMidSlots] = {};
VkFence g_mid_fence[kMidSlots] = {};
VkSemaphore g_mid_acq[kMidSlots] = {};
VkSemaphore g_mid_ren[kMidSlots] = {};
uint32_t g_mid_slot = 0;

// Async half-frame scheduler thread.
std::mutex g_sched_lock;
std::condition_variable g_sched_cv;
bool g_sched_started = false;
bool g_mid_pending = false;
uint64_t g_mid_due_ns = 0;
void (*g_mid_cb_fn)() = nullptr;
std::atomic<uint64_t> g_mid_presented_count{0};

void presenter_thread_main() {
    plat::set_thread_name("fg-presenter");
    plat::set_thread_high_priority();
    for (;;) {
        uint64_t due = 0;
        void (*fn)() = nullptr;
        {
            std::unique_lock<std::mutex> lk(g_sched_lock);
            g_sched_cv.wait(lk, [] { return g_mid_pending; });
            due = g_mid_due_ns;
            fn = g_mid_cb_fn;
        }
        // Coarse wait until ~1.5 ms before due, then fine sleep/spin for exact 8.33 ms cadence.
        for (;;) {
            const uint64_t now = plat::monotonic_ns();
            if (now >= due) break;
            const uint64_t rem = due - now;
            if (rem > 2'000'000ull) {
                std::unique_lock<std::mutex> lk(g_sched_lock);
                if (!g_mid_pending || g_mid_due_ns != due) break;
                g_sched_cv.wait_for(lk, std::chrono::nanoseconds(rem - 1'500'000ull));
            } else {
                plat::sleep_ns(int64_t(rem));
                break;
            }
        }
        bool fire = false;
        {
            std::lock_guard<std::mutex> lk(g_sched_lock);
            if (g_mid_pending && g_mid_due_ns == due && fn) {
                g_mid_pending = false;
                fire = true;
            }
        }
        if (fire && fn) {
            fn();
            g_mid_presented_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

int forced_mode() {
    static const int f = [] {
        if (const char* e = std::getenv("NX_FRAME_GEN"); e && *e)
            return e[0] == '0' ? 0 : 1;
        return -1;
    }();
    return f;
}

bool ensure_mid_pool() {
    if (g_mid_pool) return true;
    VkDevice d = vk_device();
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = vk_queue_family();
    bool ok = p_vkCreateCommandPool(d, &cp, nullptr, &g_mid_pool) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cba.commandPool = g_mid_pool;
        cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cba.commandBufferCount = kMidSlots;
        ok = p_vkAllocateCommandBuffers(d, &cba, g_mid_cb) == VK_SUCCESS;
    }
    for (uint32_t i = 0; ok && i < kMidSlots; ++i) {
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VkSemaphoreCreateInfo smi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        ok = p_vkCreateFence(d, &fi, nullptr, &g_mid_fence[i]) == VK_SUCCESS &&
             p_vkCreateSemaphore(d, &smi, nullptr, &g_mid_acq[i]) == VK_SUCCESS &&
             p_vkCreateSemaphore(d, &smi, nullptr, &g_mid_ren[i]) == VK_SUCCESS;
    }
    return ok;
}

bool make_compute_pipe(const uint32_t* spv, size_t bytes, VkPipelineLayout layout, VkPipeline& out_pipe) {
    VkDevice d = vk_device();
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes;
    mi.pCode = spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (p_vkCreateShaderModule(d, &mi, nullptr, &mod) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = layout;
    const bool ok = p_vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &out_pipe) == VK_SUCCESS;
    p_vkDestroyShaderModule(d, mod, nullptr);
    return ok;
}

bool init() {
    if (g_flow_pipe && g_warp_pipe) return ensure_mid_pool();
    if (g_failed) return false;
    VkDevice d = vk_device();

    // Pass 1 (Flow): 2 samplers (prev, curr) + 1 storage image (flow rgba16f)
    VkDescriptorSetLayoutBinding fb[3]{};
    fb[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    fb[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    fb[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo fli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    fli.bindingCount = 3;
    fli.pBindings = fb;

    // Pass 2 (Warp): 3 samplers (prev, curr, flow) + 1 storage image (out rgba8)
    VkDescriptorSetLayoutBinding wb[4]{};
    wb[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    wb[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    wb[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    wb[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo wli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    wli.bindingCount = 4;
    wli.pBindings = wb;

    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo fpl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    fpl.setLayoutCount = 1;
    fpl.pSetLayouts = &g_flow_set_layout;
    fpl.pushConstantRangeCount = 1;
    fpl.pPushConstantRanges = &range;

    VkPipelineLayoutCreateInfo wpl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    wpl.setLayoutCount = 1;
    wpl.pSetLayouts = &g_warp_set_layout;
    wpl.pushConstantRangeCount = 1;
    wpl.pPushConstantRanges = &range;

    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRing * 5},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kRing * 2},
    };
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = kRing * 2;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = sizes;

    bool ok = p_vkCreateDescriptorSetLayout(d, &fli, nullptr, &g_flow_set_layout) == VK_SUCCESS &&
              p_vkCreateDescriptorSetLayout(d, &wli, nullptr, &g_warp_set_layout) == VK_SUCCESS &&
              p_vkCreatePipelineLayout(d, &fpl, nullptr, &g_flow_layout) == VK_SUCCESS &&
              p_vkCreatePipelineLayout(d, &wpl, nullptr, &g_warp_layout) == VK_SUCCESS &&
              p_vkCreateSampler(d, &si, nullptr, &g_sampler) == VK_SUCCESS &&
              p_vkCreateDescriptorPool(d, &pi, nullptr, &g_pool) == VK_SUCCESS &&
              make_compute_pipe(kFrameGenFlowSpv, sizeof(kFrameGenFlowSpv), g_flow_layout, g_flow_pipe) &&
              make_compute_pipe(kFrameGenWarpSpv, sizeof(kFrameGenWarpSpv), g_warp_layout, g_warp_pipe);
    if (ok) {
        VkDescriptorSetLayout fl[kRing], wl[kRing];
        for (uint32_t i = 0; i < kRing; ++i) fl[i] = g_flow_set_layout, wl[i] = g_warp_set_layout;
        VkDescriptorSetAllocateInfo fai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        fai.descriptorPool = g_pool;
        fai.descriptorSetCount = kRing;
        fai.pSetLayouts = fl;
        VkDescriptorSetAllocateInfo wai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        wai.descriptorPool = g_pool;
        wai.descriptorSetCount = kRing;
        wai.pSetLayouts = wl;
        ok = p_vkAllocateDescriptorSets(d, &fai, g_flow_sets) == VK_SUCCESS &&
             p_vkAllocateDescriptorSets(d, &wai, g_warp_sets) == VK_SUCCESS;
    }
    if (ok) ok = ensure_mid_pool();
    if (!ok) {
        g_failed = true;
        log("nvn/framegen: Vulkan 2-pass compute pipeline init failed; disabled");
        return false;
    }
    log("nvn/framegen: 2x async 2-pass optical-flow frame generation initialized (8x8 RGB block flow + 3x3 median warp)");
    return true;
}

void drop_img(GpuImage& im) {
    VkDevice d = vk_device();
    if (im.view) p_vkDestroyImageView(d, im.view, nullptr);
    if (im.image) p_vkDestroyImage(d, im.image, nullptr);
    if (im.memory) p_vkFreeMemory(d, im.memory, nullptr);
    im = GpuImage{};
}

bool ensure_image(GpuImage& img, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    if (img.image && img.width == w && img.height == h && img.format == fmt) return true;
    drop_img(img);
    VkDevice d = vk_device();
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = usage;
    if (p_vkCreateImage(d, &ci, nullptr, &img.image) != VK_SUCCESS) {
        g_failed = true;
        return false;
    }
    VkMemoryRequirements req{};
    p_vkGetImageMemoryRequirements(d, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (p_vkAllocateMemory(d, &ai, nullptr, &img.memory) != VK_SUCCESS) {
        drop_img(img);
        g_failed = true;
        return false;
    }
    p_vkBindImageMemory(d, img.image, img.memory, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (p_vkCreateImageView(d, &vi, nullptr, &img.view) != VK_SUCCESS) {
        drop_img(img);
        g_failed = true;
        return false;
    }
    img.format = ci.format;
    img.width = w;
    img.height = h;
    img.mutable_format = false;
    return true;
}

bool is_rgba8(VkFormat fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB ||
           fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
}

}  // namespace

void set_frame_gen(bool on) {
    const bool prev = g_enabled.exchange(on, std::memory_order_relaxed);
    if (prev != on) {
        frame_gen_cancel_pending();
        g_hist_count = 0;
        log("nvn/framegen: %s", on ? "enabled (2x async 120 FPS)" : "disabled");
    }
}

bool frame_gen_active() {
    if (plat::fast_forward()) return false;
    const int f = forced_mode();
    return f >= 0 ? (f != 0) : g_enabled.load(std::memory_order_relaxed);
}

bool frame_gen_ready() {
    return frame_gen_active() && g_hist_count >= 2 && g_flow_pipe != VK_NULL_HANDLE && g_warp_pipe != VK_NULL_HANDLE;
}

// Captures `curr` (real frame N) into the next history slot and returns the previous frame (N-1) to display now.
GpuImage* frame_gen_capture(VkCommandBuffer cb, GpuImage& curr) {
    if (!frame_gen_active() || !is_rgba8(curr.format) || !curr.width || !curr.height) {
        g_hist_count = 0;
        return &curr;
    }
    if (!init()) return &curr;

    const uint32_t prev_idx = g_hist_head;
    const uint32_t next_idx = (g_hist_head + 1) % kHistSlots;
    const VkImageUsageFlags hist_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!ensure_image(g_hist[next_idx], curr.width, curr.height, VK_FORMAT_R8G8B8A8_UNORM, hist_usage)) return &curr;

    if (g_hist_count > 0 && (g_hist[prev_idx].width != curr.width || g_hist[prev_idx].height != curr.height)) {
        g_hist_count = 0;
    }

    transition(cb, curr, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(cb, g_hist[next_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (curr.format == g_hist[next_idx].format || curr.format == VK_FORMAT_R8G8B8A8_SRGB) {
        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = {curr.width, curr.height, 1};
        p_vkCmdCopyImage(cb, curr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         g_hist[next_idx].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    } else {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(curr.width), int32_t(curr.height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {int32_t(g_hist[next_idx].width), int32_t(g_hist[next_idx].height), 1};
        p_vkCmdBlitImage(cb, curr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         g_hist[next_idx].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    }
    g_hist[next_idx].logical_width = curr.logical_width;
    g_hist[next_idx].logical_height = curr.logical_height;
    g_hist_head = next_idx;
    if (g_hist_count < kHistSlots) g_hist_count++;

    return (g_hist_count >= 2 && g_hist[prev_idx].image) ? &g_hist[prev_idx] : &g_hist[next_idx];
}

// 2-Pass Optical Flow (8x8 RGB block motion field -> 3x3 median-filtered occlusion-aware warp) into g_mid.
GpuImage* frame_gen_interpolate(VkCommandBuffer cb) {
    if (!frame_gen_ready()) return nullptr;
    const uint32_t curr_idx = g_hist_head;
    const uint32_t prev_idx = (g_hist_head + kHistSlots - 1) % kHistSlots;
    GpuImage& prev = g_hist[prev_idx];
    GpuImage& curr = g_hist[curr_idx];
    if (!prev.image || !curr.image || prev.width != curr.width || prev.height != curr.height) return nullptr;

    const uint32_t fw = (curr.width + 7) / 8;
    const uint32_t fh = (curr.height + 7) / 8;
    const VkImageUsageFlags flow_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags mid_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!ensure_image(g_flow, fw, fh, VK_FORMAT_R16G16B16A16_SFLOAT, flow_usage)) return nullptr;
    if (!ensure_image(g_mid, curr.width, curr.height, VK_FORMAT_R8G8B8A8_UNORM, mid_usage)) return nullptr;

    transition(cb, prev, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, curr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, g_flow, VK_IMAGE_LAYOUT_GENERAL);

    const uint32_t ridx = g_next++ % kRing;
    VkDevice d = vk_device();

    // ---- Pass 1: 8x8 RGB Block Optical Flow ----
    VkDescriptorImageInfo prev_ii{g_sampler, prev.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo curr_ii{g_sampler, curr.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo flow_out_ii{VK_NULL_HANDLE, g_flow.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet fwrites[3]{};
    fwrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_flow_sets[ridx], 0, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prev_ii};
    fwrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_flow_sets[ridx], 1, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &curr_ii};
    fwrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_flow_sets[ridx], 2, 0, 1,
                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &flow_out_ii};
    p_vkUpdateDescriptorSets(d, 3, fwrites, 0, nullptr);

    struct FlowPush {
        uint32_t width, height, flow_w, flow_h;
    } fpush{curr.width, curr.height, fw, fh};
    p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_flow_pipe);
    p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_flow_layout, 0, 1, &g_flow_sets[ridx], 0, nullptr);
    p_vkCmdPushConstants(cb, g_flow_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpush), &fpush);
    p_vkCmdDispatch(cb, (fw + 7) / 8, (fh + 7) / 8, 1);

    // ---- Pass 2: 3x3 Median-Filtered Occlusion-Aware Bidirectional Warp ----
    transition(cb, g_flow, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, g_mid, VK_IMAGE_LAYOUT_GENERAL);

    VkDescriptorImageInfo flow_in_ii{g_sampler, g_flow.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo mid_out_ii{VK_NULL_HANDLE, g_mid.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wwrites[4]{};
    wwrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_warp_sets[ridx], 0, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prev_ii};
    wwrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_warp_sets[ridx], 1, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &curr_ii};
    wwrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_warp_sets[ridx], 2, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &flow_in_ii};
    wwrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_warp_sets[ridx], 3, 0, 1,
                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mid_out_ii};
    p_vkUpdateDescriptorSets(d, 4, wwrites, 0, nullptr);

    struct WarpPush {
        uint32_t width, height;
        float alpha, scene_cut_thresh;
    } wpush{curr.width, curr.height, 0.5f, 0.24f};
    p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_warp_pipe);
    p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_warp_layout, 0, 1, &g_warp_sets[ridx], 0, nullptr);
    p_vkCmdPushConstants(cb, g_warp_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(wpush), &wpush);
    p_vkCmdDispatch(cb, (curr.width + 15) / 16, (curr.height + 15) / 16, 1);

    g_mid.logical_width = curr.logical_width;
    g_mid.logical_height = curr.logical_height;
    return &g_mid;
}

bool frame_gen_begin_mid_cb(VkCommandBuffer& cb, VkFence& fence, VkSemaphore& acq, VkSemaphore& ren) {
    if (!g_mid_pool) return false;
    const uint32_t slot = g_mid_slot++ % kMidSlots;
    VkDevice d = vk_device();
    if (p_vkWaitForFences(d, 1, &g_mid_fence[slot], VK_TRUE, 1'000'000'000ull) != VK_SUCCESS) return false;
    if (p_vkResetCommandBuffer(g_mid_cb[slot], 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (p_vkBeginCommandBuffer(g_mid_cb[slot], &bi) != VK_SUCCESS) return false;
    cb = g_mid_cb[slot];
    fence = g_mid_fence[slot];
    acq = g_mid_acq[slot];
    ren = g_mid_ren[slot];
    return true;
}

void frame_gen_schedule_mid(uint64_t due_ns, void (*present_cb)()) {
    std::lock_guard<std::mutex> lk(g_sched_lock);
    if (!g_sched_started) {
        g_sched_started = true;
        std::thread(presenter_thread_main).detach();
    }
    g_mid_due_ns = due_ns;
    g_mid_cb_fn = present_cb;
    g_mid_pending = true;
    g_sched_cv.notify_one();
}

void frame_gen_cancel_pending() {
    std::lock_guard<std::mutex> lk(g_sched_lock);
    g_mid_pending = false;
}

void frame_gen_forget_image(VkImage image) {
    if (!image) return;
    auto it = g_unorm_views.find(image);
    if (it != g_unorm_views.end()) {
        if (it->second) p_vkDestroyImageView(vk_device(), it->second, nullptr);
        g_unorm_views.erase(it);
    }
}

void frame_gen_release() {
    frame_gen_cancel_pending();
    g_hist_count = 0;
    VkDevice d = vk_device();
    for (auto& kv : g_unorm_views) {
        if (kv.second) p_vkDestroyImageView(d, kv.second, nullptr);
    }
    g_unorm_views.clear();
    for (auto& h : g_hist) drop_img(h);
    drop_img(g_flow);
    drop_img(g_mid);
    if (g_mid_pool) {
        for (uint32_t i = 0; i < kMidSlots; ++i) {
            if (g_mid_fence[i]) p_vkDestroyFence(d, g_mid_fence[i], nullptr), g_mid_fence[i] = VK_NULL_HANDLE;
            if (g_mid_acq[i]) p_vkDestroySemaphore(d, g_mid_acq[i], nullptr), g_mid_acq[i] = VK_NULL_HANDLE;
            if (g_mid_ren[i]) p_vkDestroySemaphore(d, g_mid_ren[i], nullptr), g_mid_ren[i] = VK_NULL_HANDLE;
        }
        p_vkDestroyCommandPool(d, g_mid_pool, nullptr);
        g_mid_pool = VK_NULL_HANDLE;
    }
}

}  // namespace nx::nvn
