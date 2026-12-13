// Temporal Upscaling & Native AA for SuperstarsRecomp:
//   mode 4: Native Vulkan Temporal AA / Upscaler ("FSR 3 / Temporal AA" — temporal_resolve.comp:
//           YCoCg variance clipping + 5-tap Catmull-Rom reprojection + CAS sharpening, all GPUs, zero external DLLs)
//   mode 5: NVIDIA DLSS / DLAA (nvngx_dlss.dll via NVIDIA NGX Vulkan SDK; falls back to mode 4 on non-RTX GPUs)
//
// Motion vectors are synthesized at full render resolution using a 2-pass dense GPU optical-flow compute pipeline
// (mv_flow.comp -> mv_upsample.comp) following the standard prev_px - curr_px convention in render pixels, with static
// UI/HUD text cleanly locked to zero motion to eliminate ghosting.
#include "nvn_vk.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>

#include "../platform.h"

#if defined(_WIN32)
#include <windows.h>
#endif

#if defined(NX_HAVE_DLSS) || defined(NX_HAVE_DLSS_DYN)
#include "nvsdk_ngx.h"
#include "nvsdk_ngx_vk.h"
#include "nvsdk_ngx_helpers_vk.h"
#endif

namespace nx::nvn {

using namespace nx::vk;

namespace {

const uint32_t kMvFlowSpv[] = {
#include "mv_flow.comp.inc"
};
const uint32_t kMvUpsampleSpv[] = {
#include "mv_upsample.comp.inc"
};
const uint32_t kTemporalResolveSpv[] = {
#include "temporal_resolve.comp.inc"
};

struct ComputePass {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};
ComputePass g_mv_flow, g_mv_up, g_resolve;
VkSampler g_linear_sampler = VK_NULL_HANDLE;
VkSampler g_nearest_sampler = VK_NULL_HANDLE;
VkDescriptorPool g_pool = VK_NULL_HANDLE;
constexpr uint32_t kRing = 16;
VkDescriptorSet g_flow_sets[kRing] = {};
VkDescriptorSet g_up_sets[kRing] = {};
VkDescriptorSet g_resolve_sets[kRing] = {};
uint32_t g_ring_idx = 0;
bool g_pipe_failed = false;

GpuImage g_prev_color;   // copy of previous frame's render-res src
GpuImage g_flow;         // 1/4-res RGBA16F coarse motion vectors
GpuImage g_mv;           // full render-res RG16F motion vectors (prev_px - curr_px)
GpuImage g_dummy_depth;  // D32_SFLOAT cleared to 0.5f fallback
GpuImage g_out[2];       // ping-pong fit-res RGBA8_UNORM temporal history / output
uint32_t g_out_idx = 0;
std::map<std::pair<VkImage, VkImageView>, VkImageView> g_unorm_views;

uint32_t g_render_w = 0, g_render_h = 0, g_fit_w = 0, g_fit_h = 0;
VkFormat g_prev_fmt = VK_FORMAT_UNDEFINED;
bool g_has_prev = false;
int g_last_temporal_mode = 0;
uint64_t g_last_time_ns = 0;
std::atomic<GpuImage*> g_depth_hint{nullptr};

#if defined(_WIN32)
std::wstring exe_directory_w() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L".";
    for (DWORD i = n; i > 0; --i) {
        if (buf[i - 1] == L'\\' || buf[i - 1] == L'/') {
            buf[i - 1] = L'\0';
            break;
        }
    }
    return buf;
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return L".";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) return L".";
    std::wstring out(size_t(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
    return out;
}
#endif

void drop_img(GpuImage& im) {
    VkDevice d = vk_device();
    if (!d) {
        im = GpuImage{};
        return;
    }
    if (im.view) p_vkDestroyImageView(d, im.view, nullptr);
    if (im.image) p_vkDestroyImage(d, im.image, nullptr);
    if (im.memory) p_vkFreeMemory(d, im.memory, nullptr);
    im = GpuImage{};
}

bool create_img(GpuImage& img, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT, bool mutable_fmt = false) {
    if (img.image && img.width == w && img.height == h && img.format == fmt) return true;
    drop_img(img);
    VkDevice d = vk_device();
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    if (mutable_fmt) ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    if (p_vkCreateImage(d, &ci, nullptr, &img.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_vkGetImageMemoryRequirements(d, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (p_vkAllocateMemory(d, &ai, nullptr, &img.memory) != VK_SUCCESS) {
        drop_img(img);
        return false;
    }
    p_vkBindImageMemory(d, img.image, img.memory, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (p_vkCreateImageView(d, &vi, nullptr, &img.view) != VK_SUCCESS) {
        drop_img(img);
        return false;
    }
    img.format = fmt;
    img.aspect = aspect;
    img.width = w;
    img.height = h;
    img.mutable_format = mutable_fmt;
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

VkFormat unorm_counterpart(VkFormat fmt) {
    if (fmt == VK_FORMAT_R8G8B8A8_SRGB) return VK_FORMAT_R8G8B8A8_UNORM;
    if (fmt == VK_FORMAT_B8G8R8A8_SRGB) return VK_FORMAT_B8G8R8A8_UNORM;
    return fmt;
}

VkImageView get_unorm_view(const GpuImage& img) {
    VkFormat uf = unorm_counterpart(img.format);
    if (uf == img.format || !img.mutable_format) return img.view;
    VkImageView& v = g_unorm_views[{img.image, img.view}];
    if (!v) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = uf;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (p_vkCreateImageView(vk_device(), &vi, nullptr, &v) != VK_SUCCESS) v = img.view;
    }
    return v;
}

bool make_compute_pipe(ComputePass& p, const VkDescriptorSetLayoutBinding* bindings, uint32_t binding_count,
                       uint32_t push_bytes, const uint32_t* spv, size_t spv_bytes) {
    VkDevice d = vk_device();
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = binding_count;
    li.pBindings = bindings;
    if (p_vkCreateDescriptorSetLayout(d, &li, nullptr, &p.set_layout) != VK_SUCCESS) return false;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &p.set_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    if (p_vkCreatePipelineLayout(d, &pl, nullptr, &p.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = spv_bytes;
    mi.pCode = spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (p_vkCreateShaderModule(d, &mi, nullptr, &mod) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = p.layout;
    VkResult r = p_vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe);
    p_vkDestroyShaderModule(d, mod, nullptr);
    return r == VK_SUCCESS;
}

bool init_temporal_pipes() {
    if (g_mv_flow.pipe && g_mv_up.pipe && g_resolve.pipe) return true;
    if (g_pipe_failed) return false;
    VkDevice d = vk_device();

    VkDescriptorSetLayoutBinding fb[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutBinding ub[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutBinding rb[4] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkSamplerCreateInfo lsi{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    lsi.magFilter = lsi.minFilter = VK_FILTER_LINEAR;
    lsi.addressModeU = lsi.addressModeV = lsi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSamplerCreateInfo nsi = lsi;
    nsi.magFilter = nsi.minFilter = VK_FILTER_NEAREST;

    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRing * 6},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kRing * 3},
    };
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = kRing * 3;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = sizes;

    bool ok = make_compute_pipe(g_mv_flow, fb, 3, 16, kMvFlowSpv, sizeof kMvFlowSpv) &&
              make_compute_pipe(g_mv_up, ub, 2, 16, kMvUpsampleSpv, sizeof kMvUpsampleSpv) &&
              make_compute_pipe(g_resolve, rb, 4, 32, kTemporalResolveSpv, sizeof kTemporalResolveSpv) &&
              p_vkCreateSampler(d, &lsi, nullptr, &g_linear_sampler) == VK_SUCCESS &&
              p_vkCreateSampler(d, &nsi, nullptr, &g_nearest_sampler) == VK_SUCCESS &&
              p_vkCreateDescriptorPool(d, &pi, nullptr, &g_pool) == VK_SUCCESS;
    if (ok) {
        VkDescriptorSetLayout fl[kRing], ul[kRing], rl[kRing];
        for (uint32_t i = 0; i < kRing; ++i)
            fl[i] = g_mv_flow.set_layout, ul[i] = g_mv_up.set_layout, rl[i] = g_resolve.set_layout;
        auto alloc_sets = [d](VkDescriptorSetLayout* layouts, VkDescriptorSet* dst) {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = g_pool;
            ai.descriptorSetCount = kRing;
            ai.pSetLayouts = layouts;
            return p_vkAllocateDescriptorSets(d, &ai, dst) == VK_SUCCESS;
        };
        ok = alloc_sets(fl, g_flow_sets) && alloc_sets(ul, g_up_sets) && alloc_sets(rl, g_resolve_sets);
    }
    if (!ok) {
        g_pipe_failed = true;
        log("nvn/temporal: Vulkan compute pipeline init failed");
        return false;
    }
    return true;
}

void dispatch_motion_vectors(VkCommandBuffer cb, GpuImage& src, bool reset_history, uint32_t slot) {
    const uint32_t rw = src.width, rh = src.height;
    const uint32_t fw = (rw + 3) / 4, fh = (rh + 3) / 4;

    if (reset_history || !g_has_prev) {
        transition(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition(cb, g_prev_color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = {rw, rh, 1};
        p_vkCmdCopyImage(cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_prev_color.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    }

    transition(cb, g_prev_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, g_flow, VK_IMAGE_LAYOUT_GENERAL);
    transition(cb, g_mv, VK_IMAGE_LAYOUT_GENERAL);

    VkDescriptorImageInfo fi[3] = {
        {g_linear_sampler, get_unorm_view(g_prev_color), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {g_linear_sampler, get_unorm_view(src), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, g_flow.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet fw_w[3]{};
    for (int i = 0; i < 3; ++i) {
        fw_w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        fw_w[i].dstSet = g_flow_sets[slot];
        fw_w[i].dstBinding = uint32_t(i);
        fw_w[i].descriptorCount = 1;
        fw_w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        fw_w[i].pImageInfo = &fi[i];
    }
    p_vkUpdateDescriptorSets(vk_device(), 3, fw_w, 0, nullptr);

    struct {
        uint32_t width, height, flow_w, flow_h;
    } pc{rw, rh, fw, fh};

    p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mv_flow.pipe);
    p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mv_flow.layout, 0, 1, &g_flow_sets[slot], 0, nullptr);
    p_vkCmdPushConstants(cb, g_mv_flow.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    p_vkCmdDispatch(cb, (fw + 7) / 8, (fh + 7) / 8, 1);

    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = g_flow.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
    g_flow.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo ui[2] = {
        {g_nearest_sampler, g_flow.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, g_mv.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet uw_w[2]{};
    for (int i = 0; i < 2; ++i) {
        uw_w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        uw_w[i].dstSet = g_up_sets[slot];
        uw_w[i].dstBinding = uint32_t(i);
        uw_w[i].descriptorCount = 1;
        uw_w[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        uw_w[i].pImageInfo = &ui[i];
    }
    p_vkUpdateDescriptorSets(vk_device(), 2, uw_w, 0, nullptr);

    p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mv_up.pipe);
    p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mv_up.layout, 0, 1, &g_up_sets[slot], 0, nullptr);
    p_vkCmdPushConstants(cb, g_mv_up.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    p_vkCmdDispatch(cb, (rw + 7) / 8, (rh + 7) / 8, 1);

    transition(cb, g_mv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

GpuImage& select_depth(VkCommandBuffer cb, GpuImage& src) {
    GpuImage* hint = g_depth_hint.load(std::memory_order_relaxed);
    if (hint && hint->image && hint->view && hint->width == src.width && hint->height == src.height &&
        (hint->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && hint->layout != VK_IMAGE_LAYOUT_UNDEFINED &&
        (hint->format == VK_FORMAT_D32_SFLOAT || hint->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
         hint->format == VK_FORMAT_D16_UNORM)) {
        transition(cb, *hint, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        return *hint;
    }
    if (g_dummy_depth.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        transition(cb, g_dummy_depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearDepthStencilValue ds{0.5f, 0};
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        p_vkCmdClearDepthStencilImage(cb, g_dummy_depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &ds, 1, &rr);
    }
    transition(cb, g_dummy_depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return g_dummy_depth;
}

GpuImage& dispatch_native_temporal(VkCommandBuffer cb, GpuImage& src, float sharp, bool reset, uint32_t slot) {
    GpuImage& out_img = g_out[g_out_idx];
    GpuImage& hist_img = g_out[1u - g_out_idx];

    transition(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (hist_img.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        transition(cb, hist_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        p_vkCmdClearColorImage(cb, hist_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rr);
    }
    transition(cb, hist_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, out_img, VK_IMAGE_LAYOUT_GENERAL);

    VkDescriptorImageInfo ri[4] = {
        {g_linear_sampler, get_unorm_view(src), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {g_linear_sampler, hist_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {g_linear_sampler, g_mv.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, out_img.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet rw[4]{};
    for (int i = 0; i < 4; ++i) {
        rw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rw[i].dstSet = g_resolve_sets[slot];
        rw[i].dstBinding = uint32_t(i);
        rw[i].descriptorCount = 1;
        rw[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        rw[i].pImageInfo = &ri[i];
    }
    p_vkUpdateDescriptorSets(vk_device(), 4, rw, 0, nullptr);

    struct {
        uint32_t src_w, src_h, dst_w, dst_h;
        float sharpness;
        uint32_t reset;
        float pad0, pad1;
    } pc{src.width, src.height, out_img.width, out_img.height, sharp, reset ? 1u : 0u, 0.0f, 0.0f};

    p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_resolve.pipe);
    p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_resolve.layout, 0, 1, &g_resolve_sets[slot], 0,
                              nullptr);
    p_vkCmdPushConstants(cb, g_resolve.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    p_vkCmdDispatch(cb, (out_img.width + 7) / 8, (out_img.height + 7) / 8, 1);

    g_out_idx = 1u - g_out_idx;
    return out_img;
}

// ---- NVIDIA DLSS / DLAA (MSVC static NGX stub OR MinGW dynamic _nvngx.dll) ----------------------------------------

#if (defined(NX_HAVE_DLSS) || defined(NX_HAVE_DLSS_DYN)) && defined(_WIN32)
bool g_ngx_inited = false;
bool g_dlss_failed = false;
VkDevice g_ngx_device = VK_NULL_HANDLE;
NVSDK_NGX_Parameter* g_ngx_params = nullptr;
NVSDK_NGX_Handle* g_dlss_handle = nullptr;
uint32_t g_dlss_rw = 0, g_dlss_rh = 0, g_dlss_fw = 0, g_dlss_fh = 0;
NVSDK_NGX_PerfQuality_Value g_dlss_pq = NVSDK_NGX_PerfQuality_Value_MaxQuality;

#if defined(NX_HAVE_DLSS_DYN)
HMODULE g_nvngx_dll = nullptr;
using PfnNgxVkInitProjExt = NVSDK_NGX_Result(NVSDK_CONV*)(
    const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
    PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PfnNgxVkGetCaps = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter**);
using PfnNgxVkDestroyParams = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter*);
using PfnNgxVkCreateFeat1 = NVSDK_NGX_Result(NVSDK_CONV*)(VkDevice, VkCommandBuffer, NVSDK_NGX_Feature,
                                                           NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PfnNgxVkEvalFeat = NVSDK_NGX_Result(NVSDK_CONV*)(VkCommandBuffer, NVSDK_NGX_Handle*, NVSDK_NGX_Parameter*,
                                                        PFN_NVSDK_NGX_ProgressCallback);
using PfnNgxVkReleaseFeat = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Handle*);
using PfnNgxVkShutdown1 = NVSDK_NGX_Result(NVSDK_CONV*)(VkDevice);

PfnNgxVkInitProjExt p_ngx_init_proj_ext = nullptr;
PfnNgxVkGetCaps p_ngx_get_caps = nullptr;
PfnNgxVkDestroyParams p_ngx_destroy_params = nullptr;
PfnNgxVkCreateFeat1 p_ngx_create_feat1 = nullptr;
PfnNgxVkEvalFeat p_ngx_eval_feat = nullptr;
PfnNgxVkReleaseFeat p_ngx_release_feat = nullptr;
PfnNgxVkShutdown1 p_ngx_shutdown1 = nullptr;

HMODULE load_nvngx_dll() {
    if (g_nvngx_dll) return g_nvngx_dll;
    g_nvngx_dll = LoadLibraryW(L"_nvngx.dll");
    if (!g_nvngx_dll) {
        HKEY key = nullptr;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", 0, KEY_READ,
                          &key) == ERROR_SUCCESS) {
            wchar_t path[MAX_PATH] = {};
            DWORD sz = sizeof(path) - sizeof(wchar_t);
            DWORD type = 0;
            if (RegQueryValueExW(key, L"NGXPath", nullptr, &type, reinterpret_cast<LPBYTE>(path), &sz) == ERROR_SUCCESS &&
                (type == REG_SZ || type == REG_EXPAND_SZ)) {
                std::wstring full = std::wstring(path) + L"\\_nvngx.dll";
                g_nvngx_dll = LoadLibraryW(full.c_str());
            }
            RegCloseKey(key);
        }
    }
    if (!g_nvngx_dll) return nullptr;
    p_ngx_init_proj_ext =
        reinterpret_cast<PfnNgxVkInitProjExt>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_Init_ProjectID_Ext"));
    p_ngx_get_caps =
        reinterpret_cast<PfnNgxVkGetCaps>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_GetCapabilityParameters"));
    p_ngx_destroy_params =
        reinterpret_cast<PfnNgxVkDestroyParams>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_DestroyParameters"));
    p_ngx_create_feat1 =
        reinterpret_cast<PfnNgxVkCreateFeat1>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_CreateFeature1"));
    p_ngx_eval_feat =
        reinterpret_cast<PfnNgxVkEvalFeat>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_EvaluateFeature"));
    p_ngx_release_feat =
        reinterpret_cast<PfnNgxVkReleaseFeat>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_ReleaseFeature"));
    p_ngx_shutdown1 = reinterpret_cast<PfnNgxVkShutdown1>(GetProcAddress(g_nvngx_dll, "NVSDK_NGX_VULKAN_Shutdown1"));
    if (!p_ngx_init_proj_ext || !p_ngx_get_caps || !p_ngx_destroy_params || !p_ngx_create_feat1 || !p_ngx_eval_feat ||
        !p_ngx_release_feat || !p_ngx_shutdown1) {
        FreeLibrary(g_nvngx_dll);
        g_nvngx_dll = nullptr;
        return nullptr;
    }
    return g_nvngx_dll;
}

// _nvngx.dll is MSVC-compiled (reversed overload order in NVSDK_NGX_Parameter vtable); dispatch directly by slot.
void ngx_param_set_ptr(NVSDK_NGX_Parameter* p, const char* name, void* v) {
    using Fn = void (*)(NVSDK_NGX_Parameter*, const char*, void*);
    auto** vt = *reinterpret_cast<void***>(p);
    reinterpret_cast<Fn>(vt[0])(p, name, v);
}
void ngx_param_set_i(NVSDK_NGX_Parameter* p, const char* name, int v) {
    using Fn = void (*)(NVSDK_NGX_Parameter*, const char*, int);
    auto** vt = *reinterpret_cast<void***>(p);
    reinterpret_cast<Fn>(vt[3])(p, name, v);
}
void ngx_param_set_ui(NVSDK_NGX_Parameter* p, const char* name, unsigned int v) {
    using Fn = void (*)(NVSDK_NGX_Parameter*, const char*, unsigned int);
    auto** vt = *reinterpret_cast<void***>(p);
    reinterpret_cast<Fn>(vt[4])(p, name, v);
}
void ngx_param_set_f(NVSDK_NGX_Parameter* p, const char* name, float v) {
    using Fn = void (*)(NVSDK_NGX_Parameter*, const char*, float);
    auto** vt = *reinterpret_cast<void***>(p);
    reinterpret_cast<Fn>(vt[6])(p, name, v);
}
NVSDK_NGX_Result ngx_param_get_i(NVSDK_NGX_Parameter* p, const char* name, int* out) {
    using Fn = NVSDK_NGX_Result (*)(const NVSDK_NGX_Parameter*, const char*, int*);
    auto** vt = *reinterpret_cast<void***>(p);
    return reinterpret_cast<Fn>(vt[11])(p, name, out);
}
#else
inline void ngx_param_set_ptr(NVSDK_NGX_Parameter* p, const char* name, void* v) { p->Set(name, v); }
inline void ngx_param_set_i(NVSDK_NGX_Parameter* p, const char* name, int v) { p->Set(name, v); }
inline void ngx_param_set_ui(NVSDK_NGX_Parameter* p, const char* name, unsigned int v) { p->Set(name, v); }
inline void ngx_param_set_f(NVSDK_NGX_Parameter* p, const char* name, float v) { p->Set(name, v); }
inline NVSDK_NGX_Result ngx_param_get_i(NVSDK_NGX_Parameter* p, const char* name, int* out) {
    return p->Get(name, out);
}
#endif

NVSDK_NGX_Result ngx_init_vk(const wchar_t* data_dir, const NVSDK_NGX_FeatureCommonInfo* common) {
#if defined(NX_HAVE_DLSS_DYN)
    if (!load_nvngx_dll()) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return p_ngx_init_proj_ext("7d94a8e1-3b5c-4f2e-9a10-6c8b2d1e4f90", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.5.0", data_dir,
                               vk_instance(), vk_physical(), vk_device(),
                               reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk_gipa()),
                               reinterpret_cast<PFN_vkGetDeviceProcAddr>(vk_gdpa()), NVSDK_NGX_Version_API, common);
#else
    return NVSDK_NGX_VULKAN_Init_with_ProjectID(
        "7d94a8e1-3b5c-4f2e-9a10-6c8b2d1e4f90", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.5.0", data_dir, vk_instance(),
        vk_physical(), vk_device(), reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk_gipa()),
        reinterpret_cast<PFN_vkGetDeviceProcAddr>(vk_gdpa()), common);
#endif
}

NVSDK_NGX_Result ngx_get_cap_params(NVSDK_NGX_Parameter** out) {
#if defined(NX_HAVE_DLSS_DYN)
    return p_ngx_get_caps(out);
#else
    return NVSDK_NGX_VULKAN_GetCapabilityParameters(out);
#endif
}

void ngx_destroy_params(NVSDK_NGX_Parameter* p) {
#if defined(NX_HAVE_DLSS_DYN)
    if (p && p_ngx_destroy_params) p_ngx_destroy_params(p);
#else
    if (p) NVSDK_NGX_VULKAN_DestroyParameters(p);
#endif
}

NVSDK_NGX_Result ngx_create_feature1(VkDevice dev, VkCommandBuffer cb, NVSDK_NGX_Parameter* p, NVSDK_NGX_Handle** out) {
#if defined(NX_HAVE_DLSS_DYN)
    return p_ngx_create_feat1(dev, cb, NVSDK_NGX_Feature_SuperSampling, p, out);
#else
    return NVSDK_NGX_VULKAN_CreateFeature1(dev, cb, NVSDK_NGX_Feature_SuperSampling, p, out);
#endif
}

NVSDK_NGX_Result ngx_evaluate(VkCommandBuffer cb, NVSDK_NGX_Handle* h, NVSDK_NGX_Parameter* p) {
#if defined(NX_HAVE_DLSS_DYN)
    return p_ngx_eval_feat(cb, h, p, nullptr);
#else
    return NVSDK_NGX_VULKAN_EvaluateFeature_C(cb, h, p, nullptr);
#endif
}

void ngx_release_feature(NVSDK_NGX_Handle* h) {
#if defined(NX_HAVE_DLSS_DYN)
    if (h && p_ngx_release_feat) p_ngx_release_feat(h);
#else
    if (h) NVSDK_NGX_VULKAN_ReleaseFeature(h);
#endif
}

void ngx_shutdown1(VkDevice dev) {
#if defined(NX_HAVE_DLSS_DYN)
    if (p_ngx_shutdown1) p_ngx_shutdown1(dev);
#else
    NVSDK_NGX_VULKAN_Shutdown1(dev);
#endif
}

void shutdown_ngx_full() {
    if (g_dlss_handle) {
        ngx_release_feature(g_dlss_handle);
        g_dlss_handle = nullptr;
    }
    if (g_ngx_params) {
        ngx_destroy_params(g_ngx_params);
        g_ngx_params = nullptr;
    }
    if (g_ngx_inited) {
        ngx_shutdown1(g_ngx_device);
        g_ngx_inited = false;
        g_ngx_device = VK_NULL_HANDLE;
    }
    g_dlss_rw = g_dlss_rh = g_dlss_fw = g_dlss_fh = 0;
}

bool init_ngx() {
    VkDevice dev = vk_device();
    if (g_ngx_inited && g_ngx_device == dev) return true;
    if (g_ngx_inited && g_ngx_device != dev) shutdown_ngx_full();
    if (g_dlss_failed) return false;

    const std::wstring exe_dir = exe_directory_w();
    const std::wstring data_dir = utf8_to_wide(plat::data_root());
    const wchar_t* search_paths[1] = {exe_dir.c_str()};
    NVSDK_NGX_FeatureCommonInfo common{};
    common.PathListInfo.Path = search_paths;
    common.PathListInfo.Length = 1;

    NVSDK_NGX_Result r = ngx_init_vk(data_dir.c_str(), &common);
    if (NVSDK_NGX_FAILED(r)) {
        g_dlss_failed = true;
        log("nvn/dlss: NVSDK_NGX_VULKAN_Init failed (%#x) — falling back to FSR 3 / Temporal AA", unsigned(r));
        return false;
    }

    r = ngx_get_cap_params(&g_ngx_params);
    if (NVSDK_NGX_FAILED(r) || !g_ngx_params) {
        ngx_shutdown1(dev);
        g_dlss_failed = true;
        log("nvn/dlss: GetCapabilityParameters failed (%#x)", unsigned(r));
        return false;
    }

    int ss_avail = 0;
    if (NVSDK_NGX_FAILED(ngx_param_get_i(g_ngx_params, NVSDK_NGX_Parameter_SuperSampling_Available, &ss_avail)) ||
        !ss_avail) {
        int need_driver = 0;
        ngx_param_get_i(g_ngx_params, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &need_driver);
        ngx_destroy_params(g_ngx_params);
        g_ngx_params = nullptr;
        ngx_shutdown1(dev);
        g_dlss_failed = true;
        log("nvn/dlss: DLSS unavailable on this GPU (needs_driver=%d) — falling back to FSR 3 / Temporal AA",
            need_driver);
        return false;
    }

    g_ngx_inited = true;
    g_ngx_device = dev;
    log("nvn/dlss: NVIDIA NGX initialized successfully");
    return true;
}

NVSDK_NGX_PerfQuality_Value pick_dlss_quality(uint32_t rw, uint32_t rh, uint32_t fw, uint32_t fh) {
    if (rw == fw && rh == fh) return NVSDK_NGX_PerfQuality_Value_DLAA;
    const float ratio = std::max(float(fw) / float(rw), float(fh) / float(rh));
    if (ratio <= 1.55f) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    if (ratio <= 1.75f) return NVSDK_NGX_PerfQuality_Value_Balanced;
    if (ratio <= 2.10f) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
}

bool ensure_dlss(VkCommandBuffer cb, uint32_t rw, uint32_t rh, uint32_t fw, uint32_t fh) {
    if (!init_ngx()) return false;
    const NVSDK_NGX_PerfQuality_Value pq = pick_dlss_quality(rw, rh, fw, fh);
    if (g_dlss_handle && g_dlss_rw == rw && g_dlss_rh == rh && g_dlss_fw == fw && g_dlss_fh == fh && g_dlss_pq == pq)
        return true;

    if (g_dlss_handle) {
        p_vkDeviceWaitIdle(vk_device());
        ngx_release_feature(g_dlss_handle);
        g_dlss_handle = nullptr;
    }

    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_CreationNodeMask, 1u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_Width, rw);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_Height, rh);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_OutWidth, fw);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_OutHeight, fh);
    ngx_param_set_i(g_ngx_params, NVSDK_NGX_Parameter_PerfQualityValue, int(pq));
    ngx_param_set_i(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags,
                    int(NVSDK_NGX_DLSS_Feature_Flags_None));
    ngx_param_set_i(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects, 0);

    NVSDK_NGX_Result r = ngx_create_feature1(vk_device(), cb, g_ngx_params, &g_dlss_handle);
    if (NVSDK_NGX_FAILED(r) || !g_dlss_handle) {
        log("nvn/dlss: CREATE_DLSS_EXT failed (%#x) for %ux%u -> %ux%u", unsigned(r), rw, rh, fw, fh);
        g_dlss_failed = true;
        return false;
    }
    g_dlss_rw = rw;
    g_dlss_rh = rh;
    g_dlss_fw = fw;
    g_dlss_fh = fh;
    g_dlss_pq = pq;
    log("nvn/dlss: NVIDIA %s context created (%ux%u -> %ux%u)",
        pq == NVSDK_NGX_PerfQuality_Value_DLAA ? "DLAA" : "DLSS", rw, rh, fw, fh);
    return true;
}

bool dispatch_dlss(VkCommandBuffer cb, GpuImage& src, GpuImage& depth, GpuImage& out_img, float sharp, float dt_ms,
                   bool reset) {
    if (!ensure_dlss(cb, src.width, src.height, out_img.width, out_img.height)) return false;

    transition(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cb, out_img, VK_IMAGE_LAYOUT_GENERAL);

    const VkImageView color_view = get_unorm_view(src);
    const VkFormat color_fmt = (color_view != src.view) ? unorm_counterpart(src.format) : src.format;

    NVSDK_NGX_Resource_VK color_res = NVSDK_NGX_Create_ImageView_Resource_VK(
        color_view, src.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, color_fmt, src.width, src.height, false);
    NVSDK_NGX_Resource_VK depth_res = NVSDK_NGX_Create_ImageView_Resource_VK(
        depth.view, depth.image, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}, depth.format, depth.width, depth.height, false);
    NVSDK_NGX_Resource_VK mv_res = NVSDK_NGX_Create_ImageView_Resource_VK(
        g_mv.view, g_mv.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, g_mv.format, g_mv.width, g_mv.height, false);
    NVSDK_NGX_Resource_VK out_res = NVSDK_NGX_Create_ImageView_Resource_VK(
        out_img.view, out_img.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, out_img.format, out_img.width,
        out_img.height, true);

    ngx_param_set_ptr(g_ngx_params, NVSDK_NGX_Parameter_Color, static_cast<void*>(&color_res));
    ngx_param_set_ptr(g_ngx_params, NVSDK_NGX_Parameter_Output, static_cast<void*>(&out_res));
    ngx_param_set_ptr(g_ngx_params, NVSDK_NGX_Parameter_Depth, static_cast<void*>(&depth_res));
    ngx_param_set_ptr(g_ngx_params, NVSDK_NGX_Parameter_MotionVectors, static_cast<void*>(&mv_res));
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_Jitter_Offset_X, 0.0f);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_Jitter_Offset_Y, 0.0f);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_Sharpness, sharp);
    ngx_param_set_i(g_ngx_params, NVSDK_NGX_Parameter_Reset, reset ? 1 : 0);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_MV_Scale_X, 1.0f);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_MV_Scale_Y, 1.0f);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_FrameTimeDeltaInMsec, dt_ms);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, 0u);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, src.width);
    ngx_param_set_ui(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, src.height);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Pre_Exposure, 1.0f);
    ngx_param_set_f(g_ngx_params, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, 1.0f);

    NVSDK_NGX_Result r = ngx_evaluate(cb, g_dlss_handle, g_ngx_params);
    if (NVSDK_NGX_FAILED(r)) {
        log("nvn/dlss: EvaluateFeature failed (%#x)", unsigned(r));
        return false;
    }
    return true;
}
#endif

void drop_temporal_images() {
    VkDevice d = vk_device();
    for (auto& [k, v] : g_unorm_views)
        if (d && v) p_vkDestroyImageView(d, v, nullptr);
    g_unorm_views.clear();
    drop_img(g_prev_color);
    drop_img(g_flow);
    drop_img(g_mv);
    drop_img(g_dummy_depth);
    drop_img(g_out[0]);
    drop_img(g_out[1]);
    g_out_idx = 0;
    g_render_w = g_render_h = g_fit_w = g_fit_h = 0;
    g_prev_fmt = VK_FORMAT_UNDEFINED;
    g_has_prev = false;
}

bool ensure_temporal_images(uint32_t rw, uint32_t rh, VkFormat src_fmt, uint32_t fw, uint32_t fh) {
    if (g_prev_color.image && g_render_w == rw && g_render_h == rh && g_prev_fmt == src_fmt &&
        g_fit_w == fw && g_fit_h == fh) {
        return true;
    }
    p_vkDeviceWaitIdle(vk_device());
    drop_temporal_images();
    const uint32_t flw = (rw + 3) / 4, flh = (rh + 3) / 4;
    if (!create_img(g_prev_color, rw, rh, src_fmt,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true) ||
        !create_img(g_flow, flw, flh, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !create_img(g_mv, rw, rh, VK_FORMAT_R16G16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !create_img(g_dummy_depth, rw, rh, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT) ||
        !create_img(g_out[0], fw, fh, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
        !create_img(g_out[1], fw, fh, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        drop_temporal_images();
        return false;
    }
    g_render_w = rw;
    g_render_h = rh;
    g_fit_w = fw;
    g_fit_h = fh;
    g_prev_fmt = src_fmt;
    g_has_prev = false;
    g_out_idx = 0;
    return true;
}

bool is_supported_8bit(VkFormat fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB ||
           fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
}

}  // namespace

void temporal_set_depth(GpuImage* depth) { g_depth_hint.store(depth, std::memory_order_relaxed); }

void temporal_forget_image(const GpuImage& img) {
    GpuImage* expected = const_cast<GpuImage*>(&img);
    g_depth_hint.compare_exchange_strong(expected, nullptr, std::memory_order_relaxed);
    if (!img.image) return;
    for (auto it = g_unorm_views.begin(); it != g_unorm_views.end();) {
        if (it->first.first == img.image) {
            if (it->second) p_vkDestroyImageView(vk_device(), it->second, nullptr);
            it = g_unorm_views.erase(it);
        } else {
            ++it;
        }
    }
}

bool temporal_dlss_available() {
#if (defined(NX_HAVE_DLSS) || defined(NX_HAVE_DLSS_DYN)) && defined(_WIN32)
    return !g_dlss_failed;
#else
    return false;
#endif
}

bool temporal_fsr3_available() { return !g_pipe_failed; }

bool temporal_upscale_record(VkCommandBuffer cb, int mode, float sharpness_stops, GpuImage& src, GpuImage& dst,
                             VkExtent2D extent, int32_t dx0, int32_t dy0, VkExtent2D fit) {
    if (!is_supported_8bit(src.format) || !src.width || !src.height || !fit.width || !fit.height) return false;
    if (!init_temporal_pipes() || !ensure_temporal_images(src.width, src.height, src.format, fit.width, fit.height))
        return false;

    const uint64_t now_ns = plat::monotonic_ns();
    float dt_ms = g_last_time_ns ? float(double(now_ns - g_last_time_ns) / 1e6) : 16.667f;
    g_last_time_ns = now_ns;
    const bool time_reset = dt_ms > 250.0f;
    dt_ms = std::clamp(dt_ms, 1.0f, 100.0f);

    const uint32_t slot = g_ring_idx++ % kRing;
    const bool reset = !g_has_prev || (g_last_temporal_mode != mode) || time_reset;
    dispatch_motion_vectors(cb, src, reset, slot);
    GpuImage& depth = select_depth(cb, src);
    g_depth_hint.store(nullptr, std::memory_order_relaxed);

    const float sharp = std::clamp(1.0f - sharpness_stops * 0.5f, 0.0f, 1.0f);
    GpuImage* out_img = nullptr;
    bool used_dlss = false;

    if (mode == 5) {
#if (defined(NX_HAVE_DLSS) || defined(NX_HAVE_DLSS_DYN)) && defined(_WIN32)
        if (dispatch_dlss(cb, src, depth, g_out[0], sharp, dt_ms, reset)) {
            out_img = &g_out[0];
            used_dlss = true;
        }
#endif
    }
    if (!out_img) {
        out_img = &dispatch_native_temporal(cb, src, sharp, reset, slot);
    }

    g_last_temporal_mode = mode;

    // Save current color frame as history N-1 for next frame's optical flow.
    transition(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(cb, g_prev_color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy copy{};
    copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {src.width, src.height, 1};
    p_vkCmdCopyImage(cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_prev_color.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    g_has_prev = true;

    // Copy upscaled / Native AA output into swapchain target `dst` (with black pillarbox/letterbox if needed).
    transition(cb, *out_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (dx0 > 0 || dy0 > 0 || fit.width != extent.width || fit.height != extent.height) {
        VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        p_vkCmdClearColorImage(cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rr);
    }
    VkImageBlit blit{};
    blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {int32_t(fit.width), int32_t(fit.height), 1};
    blit.dstOffsets[0] = {dx0, dy0, 0};
    blit.dstOffsets[1] = {dx0 + int32_t(fit.width), dy0 + int32_t(fit.height), 1};
    p_vkCmdBlitImage(cb, out_img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

    static int last_logged = -1;
    if (last_logged != mode) {
        last_logged = mode;
        const bool is_1to1 = (src.width == fit.width && src.height == fit.height);
        log("nvn/temporal: %s (%s) %ux%u -> %ux%u",
            used_dlss ? "NVIDIA DLSS/DLAA" : "FSR 3 / Temporal AA",
            is_1to1 ? (used_dlss ? "DLAA" : "Native AA") : "Temporal Upscale",
            src.width, src.height, extent.width, extent.height);
    }
    return true;
}

void temporal_release() {
    VkDevice d = vk_device();
    if (d) p_vkDeviceWaitIdle(d);
#if (defined(NX_HAVE_DLSS) || defined(NX_HAVE_DLSS_DYN)) && defined(_WIN32)
    // Keep NGX initialized across swapchain resizes (fixes 2.5s freeze); release only the per-resolution feature.
    if (g_dlss_handle) {
        ngx_release_feature(g_dlss_handle);
        g_dlss_handle = nullptr;
    }
    g_dlss_rw = g_dlss_rh = g_dlss_fw = g_dlss_fh = 0;
#endif
    drop_temporal_images();
    if (d) {
        auto drop_pipe = [d](ComputePass& p) {
            if (p.pipe) p_vkDestroyPipeline(d, p.pipe, nullptr);
            if (p.layout) p_vkDestroyPipelineLayout(d, p.layout, nullptr);
            if (p.set_layout) p_vkDestroyDescriptorSetLayout(d, p.set_layout, nullptr);
            p = ComputePass{};
        };
        drop_pipe(g_mv_flow);
        drop_pipe(g_mv_up);
        drop_pipe(g_resolve);
        if (g_linear_sampler) p_vkDestroySampler(d, g_linear_sampler, nullptr), g_linear_sampler = VK_NULL_HANDLE;
        if (g_nearest_sampler) p_vkDestroySampler(d, g_nearest_sampler, nullptr), g_nearest_sampler = VK_NULL_HANDLE;
        if (g_pool) p_vkDestroyDescriptorPool(d, g_pool, nullptr), g_pool = VK_NULL_HANDLE;
    }
    g_depth_hint.store(nullptr, std::memory_order_relaxed);
    g_last_temporal_mode = 0;
}

}  // namespace nx::nvn
