// AMD FidelityFX Super Resolution 1 for the presented image (third_party/fsr1, MIT): when the game's final image is
// smaller than the window (an internal resolution below the window's, or a 1080p game in a 1440p/4K window), EASU
// upscales it to the window's size and RCAS sharpens it, as two compute passes into images of their own; the result
// is copied 1:1 into the swapchain image. Otherwise, and when off, the present blits as before (bilinear).
//
// Off with NX_FSR=0 (NX_FSR=1 forces it on); else the player's setting (the overlay menu, set_fsr).
// NX_DUMP_FSR=1: frame dumps (NX_DUMP_FRAMES) write the upscaled image instead of the game's.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

#include "nvn_vk.h"
#include "post_spv.h"

// The FSR headers' CPU side: FsrEasuCon / FsrRcasCon, the constants the shaders take.
#define A_CPU 1
#include "ffx_a.h"
#include "ffx_fsr1.h"

namespace nx::nvn {

using namespace nx::vk;

namespace {

std::atomic<int> g_mode{1};            // 0 Bilinear, 1 FSR 1 (EASU+RCAS), 2 NIS (Directional+RCAS), 3 CAS Sharpening, 4 FSR 3.1, 5 DLSS/DLAA
std::atomic<float> g_sharpness{0.25f};  // RCAS stops: 0 is the sharpest

struct Pass {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};
Pass g_easu, g_nis, g_rcas;
VkSampler g_sampler = VK_NULL_HANDLE;
VkDescriptorPool g_pool = VK_NULL_HANDLE;
GpuImage g_mid, g_mid_srgb, g_out;  // upscaler's output, sRGB blit intermediate (CAS), RCAS's output
VkExtent2D g_extent{};
// Per-frame ring sets for EASU, NIS, and 1:1 direct RCAS so no descriptor set is updated while in flight.
constexpr uint32_t kRing = 16;
VkDescriptorSet g_easu_sets[kRing] = {};
VkDescriptorSet g_nis_sets[kRing] = {};
VkDescriptorSet g_rcas_direct_sets[kRing] = {};
uint32_t g_easu_next = 0;
VkDescriptorSet g_rcas_set = VK_NULL_HANDLE;
VkDescriptorSet g_rcas_srgb_set = VK_NULL_HANDLE;
// UNORM views of sRGB sources (FSR/NIS/CAS work on the stored values), by image and its own view.
std::map<std::pair<VkImage, VkImageView>, VkImageView> g_unorm_views;
bool g_failed = false;

int forced() {
    static const int f = [] {
        const char* e = std::getenv("NX_FSR");
        if (!e || !*e) return -1;
        if (e[0] == '0') return 0;
        if (e[0] == '2') return 2;
        if (e[0] == '3') return 3;
        if (e[0] == '4') return 4;
        if (e[0] == '5') return 5;
        return 1;
    }();
    return f;
}

bool make_pass(Pass& p, const uint32_t* code, size_t bytes, uint32_t push_bytes) {
    VkDevice d = vk_device();
    VkDescriptorSetLayoutBinding b[2]{};
    b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 2;
    li.pBindings = b;
    if (p_vkCreateDescriptorSetLayout(d, &li, nullptr, &p.set_layout) != VK_SUCCESS) return false;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &p.set_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    if (p_vkCreatePipelineLayout(d, &pl, nullptr, &p.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes;
    mi.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (p_vkCreateShaderModule(d, &mi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = p.layout;
    VkResult r = p_vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline);
    p_vkDestroyShaderModule(d, module, nullptr);
    return r == VK_SUCCESS;
}

bool init() {
    if (g_easu.pipeline) return true;
    if (g_failed) return false;
    VkDevice d = vk_device();
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0;
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 96}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 96}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 96;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = sizes;
    if (p_vkCreateSampler(d, &si, nullptr, &g_sampler) != VK_SUCCESS ||
        p_vkCreateDescriptorPool(d, &pi, nullptr, &g_pool) != VK_SUCCESS ||
        !make_pass(g_easu, k_fsr_easu_comp, sizeof k_fsr_easu_comp, 64) ||
        !make_pass(g_nis, k_nis_scale_comp, sizeof k_nis_scale_comp, 32) ||
        !make_pass(g_rcas, k_fsr_rcas_comp, sizeof k_fsr_rcas_comp, 16)) {
        log("nvn/vk: upscaler unavailable (pipeline creation failed)");
        g_failed = true;
        return false;
    }
    log("nvn/vk: upscaler ready (FSR 1 EASU + NIS Directional + RCAS)");
    return true;
}

bool make_image(GpuImage& img, VkExtent2D e, bool srgb_blit = false) {
    VkDevice d = vk_device();
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = srgb_blit ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = srgb_blit ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {e.width, e.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = srgb_blit ? (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                         : (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if (p_vkCreateImage(d, &ci, nullptr, &img.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_vkGetImageMemoryRequirements(d, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (p_vkAllocateMemory(d, &ai, nullptr, &img.memory) != VK_SUCCESS) return false;
    p_vkBindImageMemory(d, img.image, img.memory, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    // UNORM view for srgb_blit so RCAS samples the sRGB-encoded values directly without double-gamma decoding.
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (p_vkCreateImageView(d, &vi, nullptr, &img.view) != VK_SUCCESS) return false;
    img.format = ci.format;
    img.width = e.width, img.height = e.height;
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

void drop_image(GpuImage& img) {
    VkDevice d = vk_device();
    if (img.view) p_vkDestroyImageView(d, img.view, nullptr);
    if (img.image) p_vkDestroyImage(d, img.image, nullptr);
    if (img.memory) p_vkFreeMemory(d, img.memory, nullptr);
    img = GpuImage{};
}

void write_set(VkDescriptorSet set, VkImageView sampled, VkImageLayout sampled_layout, VkImageView storage);

VkDescriptorSet make_set(const Pass& p, VkImageView sampled, VkImageLayout sampled_layout, VkImageView storage) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = g_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (p_vkAllocateDescriptorSets(vk_device(), &ai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    write_set(set, sampled, sampled_layout, storage);
    return set;
}

void write_set(VkDescriptorSet set, VkImageView sampled, VkImageLayout sampled_layout, VkImageView storage) {
    VkDescriptorImageInfo in{g_sampler, sampled, sampled_layout}, out{VK_NULL_HANDLE, storage, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2]{};
    w[0].sType = w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = w[1].dstSet = set;
    w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &in;
    w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[1].pImageInfo = &out;
    p_vkUpdateDescriptorSets(vk_device(), 2, w, 0, nullptr);
}

// The images and sets for a window of `e` pixels (re-made when it changes; the GPU is idle first).
bool ensure_size(VkExtent2D e) {
    if (g_mid.image && e.width == g_extent.width && e.height == g_extent.height) return true;
    p_vkDeviceWaitIdle(vk_device());
    drop_image(g_mid), drop_image(g_mid_srgb), drop_image(g_out);
    p_vkResetDescriptorPool(vk_device(), g_pool, 0);
    for (VkDescriptorSet& set : g_easu_sets) set = VK_NULL_HANDLE;
    for (VkDescriptorSet& set : g_nis_sets) set = VK_NULL_HANDLE;
    for (VkDescriptorSet& set : g_rcas_direct_sets) set = VK_NULL_HANDLE;
    g_rcas_set = VK_NULL_HANDLE, g_rcas_srgb_set = VK_NULL_HANDLE;
    if (!make_image(g_mid, e) || !make_image(g_out, e)) {
        log("nvn/vk: upscaler images for %ux%u failed", e.width, e.height);
        drop_image(g_mid), drop_image(g_mid_srgb), drop_image(g_out);
        return false;
    }
    if (make_image(g_mid_srgb, e, true))
        g_rcas_srgb_set = make_set(g_rcas, g_mid_srgb.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, g_out.view);
    else
        drop_image(g_mid_srgb);
    g_rcas_set = make_set(g_rcas, g_mid.view, VK_IMAGE_LAYOUT_GENERAL, g_out.view);
    for (VkDescriptorSet& set : g_easu_sets)
        if (!(set = make_set(g_easu, g_mid.view, VK_IMAGE_LAYOUT_GENERAL, g_mid.view))) return false;
    for (VkDescriptorSet& set : g_nis_sets)
        if (!(set = make_set(g_nis, g_mid.view, VK_IMAGE_LAYOUT_GENERAL, g_mid.view))) return false;
    for (VkDescriptorSet& set : g_rcas_direct_sets)
        if (!(set = make_set(g_rcas, g_mid.view, VK_IMAGE_LAYOUT_GENERAL, g_out.view))) return false;
    g_extent = e;
    log("nvn/vk: upscaler output %ux%u", e.width, e.height);
    return g_rcas_set != VK_NULL_HANDLE;
}

// A view FSR can read the source's stored (perceptual) values through: its own for UNORM formats, a UNORM view of
// an sRGB one. Null when there is none (an image not made MUTABLE_FORMAT, an HDR format).
VkImageView source_view(GpuImage& src) {
    switch (src.format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return src.view;
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_SRGB: break;
        default: return VK_NULL_HANDLE;
    }
    if (!src.mutable_format) return VK_NULL_HANDLE;
    VkImageView& v = g_unorm_views[{src.image, src.view}];
    if (!v) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = src.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = src.format == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_B8G8R8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (p_vkCreateImageView(vk_device(), &vi, nullptr, &v) != VK_SUCCESS) v = VK_NULL_HANDLE;
    }
    return v;
}

}  // namespace

void set_upscaler(int mode, float sharpness) {
    g_mode = std::clamp(mode, 0, 5);
    g_sharpness = std::clamp(sharpness, 0.0f, 2.0f);
}

void set_fsr(bool on, float sharpness) { set_upscaler(on ? 1 : 0, sharpness); }

static int active_mode() { return forced() >= 0 ? forced() : g_mode.load(); }

bool fsr_active() { return active_mode() != 0; }

bool fsr_record(VkCommandBuffer cb, GpuImage& src, GpuImage& dst, VkExtent2D extent, const int32_t* crop,
                bool allow_temporal) {
    int mode = active_mode();
    if (mode == 0 || !extent.width || !extent.height || !src.width || !src.height) return false;
    // Preserve source aspect ratio inside `extent` (pillarbox/letterbox on 21:9, 32:9, 16:10 displays; never stretch).
    VkExtent2D fit = extent;
    int32_t dx0 = 0, dy0 = 0;
    const double src_aspect = double(src.width) / double(src.height);
    const double dst_aspect = double(extent.width) / double(extent.height);
    const bool pillar_or_letter = std::fabs(src_aspect - dst_aspect) / dst_aspect > 0.02;
    if (pillar_or_letter) {
        if (dst_aspect > src_aspect) {
            fit.width = std::max(2u, std::min(extent.width, uint32_t(std::lround(double(extent.height) * src_aspect)) & ~1u));
            dx0 = int32_t(extent.width - fit.width) / 2;
        } else {
            fit.height = std::max(2u, std::min(extent.height, uint32_t(std::lround(double(extent.width) / src_aspect)) & ~1u));
            dy0 = int32_t(extent.height - fit.height) / 2;
        }
    }
    // Downsampling (src > fit) routes to the present pass's 4-tap supersampling filter.
    // Upscaling (src < fit) runs EASU/NIS/Bilinear + RCAS; 1:1 (src == fit) runs direct RCAS adaptive sharpening.
    if (src.width > fit.width || src.height > fit.height) return false;
    const bool is_1to1 = (src.width == fit.width && src.height == fit.height);
    const uint32_t lw = src.logical_width ? src.logical_width : src.width;
    const uint32_t lh = src.logical_height ? src.logical_height : src.height;
    if (crop && crop[2] > 0 && crop[3] > 0 && (crop[0] || crop[1] || uint32_t(crop[2]) != lw || uint32_t(crop[3]) != lh))
        return false;
    if (mode == 4 || mode == 5) {
        if (allow_temporal && temporal_upscale_record(cb, mode, g_sharpness.load(), src, dst, extent, dx0, dy0, fit))
            return true;
        mode = 1;  // Fall back to spatial FSR 1 on FrameGen mid-frames or if temporal backend unavailable
    }
    if (!init() || !ensure_size(fit)) return false;
    VkImageView view = source_view(src);
    if (!view) return false;

    const uint32_t ring = g_easu_next++ % kRing;
    const uint32_t gx = (fit.width + 15) / 16, gy = (fit.height + 15) / 16;

    if (is_1to1) {
        // Direct 1:1 AMD RCAS (Contrast Adaptive Sharpening) directly from src -> g_out.
        VkDescriptorSet rcas_set = g_rcas_direct_sets[ring];
        write_set(rcas_set, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, g_out.view);
        transition(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        transition(cb, g_out, VK_IMAGE_LAYOUT_GENERAL);

        AU1 rcas[4] = {};
        FsrRcasCon(rcas, g_sharpness.load());
        p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_rcas.pipeline);
        p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_rcas.layout, 0, 1, &rcas_set, 0, nullptr);
        p_vkCmdPushConstants(cb, g_rcas.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof rcas, rcas);
        p_vkCmdDispatch(cb, gx, gy, 1);
    } else {
        VkDescriptorSet rcas_set = g_rcas_set;
        if (mode == 3) {
            // CAS Sharpening on upscaled output: clean hardware bilinear stretch into g_mid (or g_mid_srgb when src
            // is _SRGB so vkCmdBlitImage preserves sRGB gamma instead of decoding sRGB->linear), then RCAS.
            const bool src_srgb = src.format == VK_FORMAT_R8G8B8A8_SRGB || src.format == VK_FORMAT_B8G8R8A8_SRGB;
            GpuImage& mid_dst = (src_srgb && g_mid_srgb.image && g_rcas_srgb_set) ? g_mid_srgb : g_mid;
            transition(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            transition(cb, mid_dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageBlit up{};
            up.srcSubresource = up.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            up.srcOffsets[1] = {int32_t(src.width), int32_t(src.height), 1};
            up.dstOffsets[1] = {int32_t(fit.width), int32_t(fit.height), 1};
            p_vkCmdBlitImage(cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, mid_dst.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &up, VK_FILTER_LINEAR);
            if (&mid_dst == &g_mid_srgb) {
                transition(cb, g_mid_srgb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                rcas_set = g_rcas_srgb_set;
            } else {
                transition(cb, g_mid, VK_IMAGE_LAYOUT_GENERAL);
            }
            transition(cb, g_out, VK_IMAGE_LAYOUT_GENERAL);
        } else {
            transition(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            transition(cb, g_mid, VK_IMAGE_LAYOUT_GENERAL);
            transition(cb, g_out, VK_IMAGE_LAYOUT_GENERAL);
            if (mode == 2) {
                // NIS-style directional edge-adaptive bicubic scaling with anti-ringing.
                VkDescriptorSet nis_set = g_nis_sets[ring];
                write_set(nis_set, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, g_mid.view);
                struct {
                    float inv_size[4];
                    uint32_t dims[4];
                } pc = {{1.0f / float(src.width), 1.0f / float(src.height), 1.0f / float(fit.width),
                         1.0f / float(fit.height)},
                        {src.width, src.height, fit.width, fit.height}};
                p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_nis.pipeline);
                p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_nis.layout, 0, 1, &nis_set, 0, nullptr);
                p_vkCmdPushConstants(cb, g_nis.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                p_vkCmdDispatch(cb, gx, gy, 1);
            } else {
                // AMD FSR 1 EASU.
                VkDescriptorSet easu_set = g_easu_sets[ring];
                write_set(easu_set, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, g_mid.view);
                AU1 easu[16] = {};
                FsrEasuCon(easu, easu + 4, easu + 8, easu + 12, AF1(src.width), AF1(src.height), AF1(src.width),
                           AF1(src.height), AF1(fit.width), AF1(fit.height));
                p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_easu.pipeline);
                p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_easu.layout, 0, 1, &easu_set, 0, nullptr);
                p_vkCmdPushConstants(cb, g_easu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof easu, easu);
                p_vkCmdDispatch(cb, gx, gy, 1);
            }

            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = g_mid.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                   nullptr, 0, nullptr, 1, &b);
        }

        AU1 rcas[4] = {};
        FsrRcasCon(rcas, g_sharpness.load());
        p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_rcas.pipeline);
        p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_rcas.layout, 0, 1, &rcas_set, 0, nullptr);
        p_vkCmdPushConstants(cb, g_rcas.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof rcas, rcas);
        p_vkCmdDispatch(cb, gx, gy, 1);
    }

    transition(cb, g_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (pillar_or_letter) {
        VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        p_vkCmdClearColorImage(cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rr);
    }
    VkImageBlit blit{};
    blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {int32_t(fit.width), int32_t(fit.height), 1};
    blit.dstOffsets[0] = {dx0, dy0, 0};
    blit.dstOffsets[1] = {dx0 + int32_t(fit.width), dy0 + int32_t(fit.height), 1};
    p_vkCmdBlitImage(cb, g_out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     1, &blit, VK_FILTER_NEAREST);
    static int last_logged_mode = -1;
    if (last_logged_mode != mode) {
        last_logged_mode = mode;
        const char* names[] = {"Off", "FSR 1", "NIS (Directional)", "CAS Sharpening"};
        log("nvn/vk: upscaler %s (%s) %ux%u -> %ux%u (sharpness %.2f stops)", names[mode],
            is_1to1 ? "1:1 RCAS" : "scaled+RCAS", src.width, src.height, extent.width, extent.height,
            double(g_sharpness.load()));
    }
    return true;
}

GpuImage* fsr_output() {
    static const bool dump = std::getenv("NX_DUMP_FSR") != nullptr;
    return dump && g_out.image ? &g_out : nullptr;
}

void fsr_forget_image(VkImage image) {
    if (!image) return;
    for (auto it = g_unorm_views.begin(); it != g_unorm_views.end();) {
        if (it->first.first == image) {
            if (it->second) p_vkDestroyImageView(vk_device(), it->second, nullptr);
            it = g_unorm_views.erase(it);
        } else {
            ++it;
        }
    }
}

void fsr_release() {
    temporal_release();
    if (!g_mid.image && g_unorm_views.empty()) return;
    p_vkDeviceWaitIdle(vk_device());
    for (auto& [k, v] : g_unorm_views)
        if (v) p_vkDestroyImageView(vk_device(), v, nullptr);
    g_unorm_views.clear();
    if (!g_mid.image) return;
    drop_image(g_mid), drop_image(g_mid_srgb), drop_image(g_out);
    if (g_pool) p_vkResetDescriptorPool(vk_device(), g_pool, 0);
    for (VkDescriptorSet& set : g_easu_sets) set = VK_NULL_HANDLE;
    for (VkDescriptorSet& set : g_nis_sets) set = VK_NULL_HANDLE;
    for (VkDescriptorSet& set : g_rcas_direct_sets) set = VK_NULL_HANDLE;
    g_rcas_set = VK_NULL_HANDLE, g_rcas_srgb_set = VK_NULL_HANDLE, g_extent = {};
}

}  // namespace nx::nvn
