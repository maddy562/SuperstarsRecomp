// The Vulkan side of NVN, shared between nvn_vk.cpp (device, images, submit, present) and nvn_draw.cpp (pipelines,
// resources, draws). Everything here runs under the GPU lock taken by gpu_submit / gpu_present.
#pragma once

#include <string>
#include <vector>

#include "nvn.h"
#include "vk_gen.h"

namespace nx::nvn {

struct GpuImage {
    bool uw = false;  // The host image belongs to an ultrawide render target.
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t allocation_size = 0;  // Vulkan allocation size for VRAM diagnostics
    bool shared_memory = false;    // allocated in non-device-local memory after dedicated VRAM filled up
    VkImageView view = VK_NULL_HANDLE;  // every level and layer
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t width = 0, height = 0, levels = 1, layers = 1, depth = 1;  // Vulkan extent; depth: 3D images only
    uint32_t logical_width = 0, logical_height = 0;  // guest extent before internal-resolution scaling
    float render_scale = 1.0f;  // Vulkan extent / guest extent, for shaders and NVN pixel coordinates
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool rendered = false;  // written by the GPU: never re-uploaded from guest memory
    bool uploaded = false;  // filled from the texture's pool memory
    // Given texels by nvnTextureWriteTexels: those never reach guest memory here, so it is not uploaded from there
    // again (a pool flush over it wiped the light probes' direction map, docs/nvn/DEBUG.md #49).
    bool texels = false;
    VkComponentMapping swizzle{};  // for sampling (attachment views stay identity)
    bool storage = false;          // created with VK_IMAGE_USAGE_STORAGE_BIT (compute shaders write it)
    bool storage_dirty = false;    // written via StorageImage since last shader barrier
    bool mutable_format = true;
    uint64_t rendered_at = 0;      // the pass-end serial of the last pass that rendered into it (nvn_draw.cpp, G4)
    uint64_t rendered_frame = 0;   // g_frame + 1 at that pass's end (0: never rendered): may a draw into it skip a frame

    // An R8 texture always read as (1, 1, 1, R) (a glyph cache): stored as RGBA8 (255, 255, 255, R) and sampled
    // without swizzle. MoltenVK returned alpha 0 for that view swizzle on a 2D-array view, so all text was invisible.
    bool alpha_from_r = false;
    uint32_t nvn_format = 0;  // the texture's NVN format
    uint64_t pool = 0, pool_offset = 0, pool_size = 0;  // guest NVN texture storage range (alias diagnostics)
    uint32_t scale_target_w = UINT32_MAX;  // cached internal_resolution_target_width() for O(1) image_of() fast path
    int scale_shadow = -1;                 // cached shadow_scale_multiplier()
    bool scale_rt = false;                 // cached is_rt flag when scale was validated
    bool is_button_atlas = false;          // true only for the 3 MPS BFFNT button icon sheets
    VkImageView button_views[3] = {};      // 0=Xbox, 1=PlayStation, 2=Keyboard
};

struct GpuImageMemoryStats {
    uint64_t live_bytes = 0, peak_bytes = 0;
    uint64_t live_allocations = 0, allocations = 0, frees = 0;
    uint64_t shared_bytes = 0, shared_allocations = 0;
};
GpuImageMemoryStats gpu_image_memory_stats();
void gpu_image_memory_allocated(uint64_t bytes, bool shared = false);
void gpu_image_memory_freed(uint64_t bytes, bool shared = false);
uint64_t trim_reusable_image_cache();
uint64_t reclaim_reusable_images_now();  // caller holds gpu_lock()

VkDevice vk_device();
VkInstance vk_instance();     // for the overlay (overlay/overlay_vk.cpp)
uint32_t vk_queue_family();
void* vk_gipa();              // the loader's vkGetInstanceProcAddr
void* vk_gdpa();              // vkGetDeviceProcAddr
VkQueue vk_queue();
// nvn_fsr.cpp: spatial upscaling & adaptive sharpening of the presented image (0 Bilinear, 1 FSR 1, 2 NIS, 3 CAS,
// 4 FSR 3.1 Native AA/Upscale, 5 NVIDIA DLSS/DLAA).
void set_fsr(bool on, float sharpness_stops);
void set_upscaler(int mode, float sharpness_stops);
bool fsr_active();
// Upscales `src` into swapchain image `dst` (left in TRANSFER_DST_OPTIMAL) when FSR is on and `src` is smaller than
// `extent`; false otherwise (the caller blits).
bool fsr_record(VkCommandBuffer cb, GpuImage& src, GpuImage& dst, VkExtent2D extent, const int32_t* crop,
                bool allow_temporal = true);
GpuImage* fsr_output();  // the last upscaled image, for frame dumps with NX_DUMP_FSR=1 (else null)
void fsr_forget_image(VkImage image);
void fsr_release();      // the swapchain goes away
// nvn_temporal.cpp: Temporal upscaling & Native AA (AMD FSR 3.1.4 + NVIDIA DLSS / DLAA).
void temporal_set_depth(GpuImage* depth);
void temporal_forget_image(const GpuImage& img);
bool temporal_upscale_record(VkCommandBuffer cb, int mode, float sharpness_stops, GpuImage& src, GpuImage& dst,
                             VkExtent2D extent, int32_t dx0, int32_t dy0, VkExtent2D fit);
void temporal_release();
bool temporal_dlss_available();
bool temporal_fsr3_available();
// nvn_fxaa.cpp: Post-process anti-aliasing on the presented image (0 Off, 1 FXAA, 2 SMAA; NX_AA / NX_FXAA).
void set_fxaa(bool on);
void set_aa_mode(int mode);
GpuImage* fxaa_record(VkCommandBuffer cb, GpuImage& src);  // the anti-aliased image, or null (off, or not RGBA8)
void fxaa_forget_image(VkImage image);
void fxaa_release();
// nvn_framegen.cpp: 2x GPU optical-flow frame generation (60 FPS -> 120 FPS; NX_FRAME_GEN=0|1).
// Uses a 3-frame GPU history ring (N-2/N-1/N) + dedicated 8.33 ms async half-frame presenter thread so the
// interpolated mid-frame lands on the display exactly halfway between real frames without stalling the game thread.
void set_frame_gen(bool on);
bool frame_gen_active();
bool frame_gen_ready();
GpuImage* frame_gen_capture(VkCommandBuffer cb, GpuImage& curr);  // returns display image (prev N-1 when ready)
GpuImage* frame_gen_interpolate(VkCommandBuffer cb);              // interpolates hist[N-1] <-> hist[N] -> g_mid
bool frame_gen_begin_mid_cb(VkCommandBuffer& cb, VkFence& fence, VkSemaphore& acq, VkSemaphore& ren);
void frame_gen_schedule_mid(uint64_t due_ns, void (*present_cb)());
void frame_gen_cancel_pending();
void frame_gen_forget_image(VkImage image);
void frame_gen_release();
bool precompile_shaders_now();

// nvn_button_icons.cpp: live in-game Xbox / PlayStation / Keyboard button atlas replacement for MPS BFFNT sheets.
void button_icons_begin_frame();
void button_icons_on_upload(VkCommandBuffer cb, const Texture& t, GpuImage& img,
                            const uint8_t* linear_blocks, size_t linear_size);
VkImageView button_icons_view(const GpuImage& img);
void button_icons_release();
// nvn_sampler.cpp: anisotropic filtering (0 the game's, 2..16) and texture MIP LOD sharpness (0..3); live.
void set_anisotropy(int level);
void set_texture_lod_bias(int level);
// nvn_image.cpp: shadow map resolution multiplier (1, 2, 4); applies on texture creation / restart.
void set_shadow_scale(int mult);
// The player's VSync (0 On: FIFO, 1 Fast: MAILBOX else IMMEDIATE, 2 Adaptive: FIFO_RELAXED, 3 Off: IMMEDIATE);
// a change re-makes the swapchain at the next present. NX_VSYNC=on|fast|adaptive|off overrides it.
void set_vsync(int mode);
// The player's frame rate cap, 60 or 30 (nvn_queue.cpp, pace_present). NX_FPS_CAP=30|60 overrides it.
void set_frame_cap(int fps);
// HDR output (nvn_hdr.cpp, docs/HDR.md): an scRGB swapchain and a final pass with paper white, the highlights and a
// rolloff to the display's peak. `on` is read once, when the Vulkan instance is made (a change applies after a
// restart); the others apply from the next frame. NX_HDR=0|1 (and NX_HDR_PEAK, ...) override the settings.
void set_hdr(bool on, int peak_nits, int paper_white_nits, int highlights_percent, int highlight_start_percent);
// The SDR look: the game's sRGB encode followed by the display's own gamma (0: none, the linear picture as it is;
// 1: gamma 2.2, 2: 2.4). Live. NX_HDR_SDR_EOTF=0|1|2 overrides it.
void set_hdr_sdr_eotf(int mode);
// Scene grading, all percent with 100 neutral (nvn_hdr.cpp): applied by the composite replacement to the 3D scene only,
// through the support buffer. hdr_grading() fills the 8 words (false: neutral, the buffer stays as without HDR).
void set_hdr_grading(int exposure_percent, int contrast_percent, int shadows_percent, int saturation_percent,
                     int highlight_saturation_percent);
bool hdr_grading(float out[8]);
bool hdr_wanted();
// The HDR replacement of a shader (<data root>/spirv-renodx/<hash>.spv, made by tools/renodx_wonder.py) when HDR output is
// on and the file is there, else "": the same program with the game's tone curve opened up past SDR white.
std::string hdr_spirv_override(const std::string& hash);
bool hdr_output();  // the surface took an scRGB swapchain: window textures are RGBA16F, the HDR pass runs
bool hdr_active();  // the pass and its source image are made
bool hdr_targets(VkFormat format, const std::vector<VkImage>& images, VkExtent2D extent);  // with the swapchain
GpuImage* hdr_source();  // where the blit writes in HDR mode (the swapchain's size), null when the pass is not made
void hdr_clear_source(VkCommandBuffer cb, float r, float g, float b);  // nothing to blit: a plain colour
// The overlay onto hdr_source(), then hdr_source() -> swapchain image `index`, left PRESENT_SRC. False: nothing was
// recorded on the swapchain image.
bool hdr_record(VkCommandBuffer cb, uint32_t index);
void hdr_release();  // before the swapchain is destroyed
void hold_frame_cap(int fps);  // a lower cap for a moment (0: release); the setting is untouched
int held_frame_cap();          // the hold in force, 0: none
bool vk_depth_clip_control();
// VK_EXT_fragment_shader_interlock (fragmentShaderPixelInterlock) is enabled (nvn_vk.cpp).
bool vk_fragment_interlock();
// VK_EXT_graphics_pipeline_library is enabled and used (nvn_pipeline.cpp; NX_GPL, nvn_vk.cpp).
bool vk_gpl();
// VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT works (Vulkan 1.3 pipelineCreationCacheControl).
bool vk_pipeline_cache_control();
// VK_EXT_robustness2 (robustBufferAccess2): out-of-bounds UBO/SSBO reads return 0 in hardware (avoids 4KB/64KB zero-padding).
bool vk_robust_buffer_access2();
uint64_t vk_robust_ubo_align();
uint64_t vk_robust_ssbo_align();
struct AdvancedBlendCaps {
    bool supported = false;
    uint32_t max_attachments = 0;
    bool independent_blend = false;
    bool non_premult_src = false;
    bool non_premult_dst = false;
    bool correlated_overlap = false;
    bool all_ops = false;
    bool coherent = false;
};
const AdvancedBlendCaps& vk_advanced_blend();
// The serial the submit being recorded will get (nvn_frames.cpp): a handle it uses may go once
// frame_completed() reaches it.
uint64_t frame_recording_serial();
// The core features the device was created with (all the GPU has): depthClamp, depthBiasClamp, depthBounds, ...
const VkPhysicalDeviceFeatures& vk_features();
VkPhysicalDevice vk_physical();
// nvn_gpu_pick.cpp: logs every device and returns the one NX_GPU asks for (default: the first discrete GPU).
VkPhysicalDevice pick_physical_device(const std::vector<VkPhysicalDevice>& devices);
const VkPhysicalDeviceMemoryProperties& vk_memory_properties();
uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want);

// The image behind an NVN texture (guest NVNtexture*), made on first use.
GpuImage* image_of(uint64_t texture);
GpuImage* latest_overlapping_shadow_image(uint64_t texture, GpuImage* image);
// NX_1D_IMAGES=1 (bisecting, nvn_pipeline.cpp): NVN 1D and 1D-array textures as Vulkan 1D images, the old way. By
// default they are 2D / 2D-array images of height 1, which the translated shaders (1D sampled as 2D) can view (G8).
bool vk_1d_images();
void transition(VkCommandBuffer cb, GpuImage& img, VkImageLayout to);
// nvn_present.cpp: the window texture drawn into the swapchain (rotated, fit, alpha 1) instead of blitted.
bool present_pass_wanted();
bool present_pass_ready();
bool present_pass_targets(VkFormat format, const std::vector<VkImage>& images, VkExtent2D extent,
                          VkSurfaceTransformFlagBitsKHR transform, bool force = false);
bool present_pass_record(VkCommandBuffer cb, GpuImage& src, const int32_t* crop, uint32_t index);
void present_pass_release();  // its views of the swapchain images, before the swapchain is destroyed
bool present_pass_failed();   // the pass could not be made: frames are blitted, upright
GpuImage* present_pass_test_target();  // NX_PRESENT_TEST: an offscreen "display" for the pass (headless dumps)
// nvn_bc.cpp: BC textures decoded on the CPU where the GPU has no textureCompressionBC (NX_FORCE_BC_DECODE=1 anyway).
bool bc_host_decode(uint32_t nvn_format);         // a BC format this device cannot sample (BC6H excepted)
VkFormat bc_decoded_format(uint32_t nvn_format);  // what it is stored as instead
uint32_t bc_decoded_bytes(uint32_t nvn_format);   // bytes per texel of that
void bc_decode(uint32_t nvn_format, const uint8_t* blocks, uint32_t width, uint32_t height, uint32_t slices,
               uint8_t* out);  // tightly packed blocks -> tightly packed texels
bool bc_view_format(const GpuImage& img, uint32_t nvn, VkFormat& out);  // a view of a decoded image

// Per-submit upload memory (host visible, coherent), reset at every submit: data the replayed commands read from
// guest memory is copied here at replay time (vertex, index, uniform, storage data, texture staging).
struct Upload {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0;
    uint8_t* ptr = nullptr;
};
// What it is bound as, and GPU copies within it and dispatch arguments read from it (nvn_written.cpp).
constexpr VkBufferUsageFlags kUploadUsage =
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
Upload upload_alloc(uint64_t size, uint64_t align);
// nvn_frames.cpp: a buffer of its own for one big texture upload (a copy source, or a storage buffer of the ASTC
// decoder), freed when the submit being recorded retires.
Upload staging_alloc(uint64_t size);
// nvn_pipeline_cache.cpp: the on-disk pipeline cache, and the cost of what the replay creates (logged per window).
VkPipelineCache pipeline_cache();
void pipeline_cache_save(bool force = false);
void save_pipeline_keys(bool force = false);
void flush_pipeline_cache();  // safe point for explicit, orderly application shutdown
void note_pipeline_cache_changed();
void note_pipeline_created(uint64_t ns);
void note_astc_decoded(uint64_t ns);
void creation_log(uint64_t frames);
Upload upload(const void* data, uint64_t size, uint64_t align);

// Descriptor sets for this submit (freed when it completes).
VkDescriptorSet descriptor_set(VkDescriptorSetLayout layout);
VkDescriptorPool make_descriptor_pool();

// A lost device or a submit running past 2 s: the process ends at once (docs/nvn/DEBUG.md #22).
[[noreturn]] void gpu_hung(const char* why);

// A compute shader's storage buffer, copied back to guest memory once the submit completed: (upload copy, guest
// address, size).
struct WriteBack {
    uint8_t* from;
    uint8_t* to;
    uint64_t size;
    // The guest bytes as they were when the copy was made: only what the GPU changed goes back (nvn_written.cpp).
    std::shared_ptr<std::vector<uint8_t>> before;
};
void apply_write_back(const WriteBack& w);  // nvn_written.cpp
std::vector<WriteBack> draw_take_write_backs();  // nvn_draw.cpp: this submit's, for an asynchronous submit
void debug_dump_textures(uint64_t frame);  // nvn_debug.cpp: NX_DUMP_TEXTURES and the requested ones
void debug_dump_requested(uint64_t n);      // nvn_debug.cpp: NX_DUMP_ON_TARGET / NX_DUMP_ON_FS
void debug_dump_add(uint64_t texture);  // nvn_debug.cpp: read back at the end of this submit

// nvn_frames.cpp: submits that are not waited for (NX_PIPELINED, NX_ASYNC_GPU). Slots of command buffers, fences,
// descriptor pool and ring stretch; retired (fences waited, write-backs copied if not yet) on reuse, when the ring is
// full, or when something waits for them.
bool async_gpu();  // the slots are in use (either mode)
bool pipelined();  // NX_PIPELINED: fences not waited for, write-backs copied before gpu_submit returns
// The extensions and memory types that the Android performance plan depends on, logged once (nvn_caps.cpp).
void log_device_caps(VkPhysicalDevice physical, const std::vector<VkExtensionProperties>& extensions);
uint32_t upload_memory_type(uint32_t bits);
bool native_r11g11b10();
bool ubwc_flags();  // MUTABLE_FORMAT only with a format list (nvn_caps.cpp; Android)  // NVN 0x3f as B10G11R11_UFLOAT (nvn_caps.cpp; Android)  // the upload ring's memory type (nvn_caps.cpp)
void frame_init(VkCommandPool pool, uint32_t family, VkBuffer ring, uint8_t* ring_ptr, uint64_t ring_size);
VkCommandBuffer frame_begin(bool replay);  // NX_ASYNC_GPU, replay: submits with write-backs retired first
VkSemaphore frame_acquire_semaphore();
VkSemaphore frame_rendered_semaphore(uint32_t image);
void frame_submit(VkSemaphore wait, VkSemaphore signal, std::vector<WriteBack> write_backs, bool wait_done);
void frame_wait_all();
uint64_t frame_upload_used();
uint64_t frame_ring_size();  // the slots' upload ring (0: synchronous submits, no ring)
uint64_t frame_completed();  // the serial of the last retired submit (for free_retired_images)
uint32_t frame_descriptor_sets_used();
Upload frame_upload_alloc(uint64_t size, uint64_t align);
VkDescriptorSet frame_descriptor_set(VkDescriptorSetLayout layout);
// Pipelined: a submit with dispatches is split after the last one; its first part is queued at once and carries the
// write-backs. frame_plan_split counts the submit's DispatchCompute commands and returns the last top-level list that
// has one (SIZE_MAX: no split). frame_split ends the first part and returns the command buffer of the rest (once per
// submit; outside the mode it returns `cb`). frame_after_dispatch is for replay_list, after each DispatchCompute: it
// splits right after the last one. frame_cb: the command buffer to go on with (after a call that may have split).
size_t frame_plan_split(const std::vector<std::shared_ptr<CmdList>>& lists);
VkCommandBuffer frame_split(VkCommandBuffer cb);
VkCommandBuffer frame_after_dispatch(VkCommandBuffer cb);
VkCommandBuffer frame_cb(VkCommandBuffer cb);
// Chunks (nvn_frames.cpp, NX_SUBMIT_CHUNK_DRAWS): for replay_list before each command, with the draws done so far;
// returns the command buffer to go on with (a new part once enough draws were recorded).
VkCommandBuffer frame_chunk(VkCommandBuffer cb, uint64_t draws, bool pass_open);
// Host time inside vkQueueSubmit (with vkEndCommandBuffer: Metal encoding) and inside vkWaitForFences, running
// totals in every mode (the synchronous path adds its own).
struct FrameTimes {
    uint64_t encode_ns = 0, fence_ns = 0;
};
FrameTimes& frame_times();
void frame_log(uint64_t frames);  // the mode's counters, with the timing log
void free_retired_images(uint64_t completed);
// A GPU-written image of a destroyed texture with the same memory and shape (nvn_frames.cpp), or null.
std::shared_ptr<GpuImage> reuse_image(const Texture& t);  // images of textures destroyed before submit `completed` + 1
void retire_image(std::shared_ptr<GpuImage> img);         // defer destruction of a replaced image until submits finish

// nvn_debug.cpp: NX_DUMP_FRAMES, the presented texture read back (recorded into the present's command buffer, written
// after its fence).
uint32_t frame_dump_every();
bool frame_dump_due(uint64_t presents);  // NX_DUMP_FRAMES, or a dump_frames file in the data folder
bool frame_dump_record(VkCommandBuffer cb, GpuImage& img);
void frame_dump_write(const GpuImage& img, uint64_t frame);
void request_screenshot();
bool take_screenshot_request();
void screenshot_write_png(const GpuImage& img);
// Startup shader preparation progress (nvn_vk.cpp): to the platform and the overlay's compile screen, which is
// presented from here (at most every 33 ms) while the game has not drawn yet. kind 0: shaders, 1: recorded pipelines.
void prep_progress(uint64_t done, uint64_t total, bool visible, int kind);
// Before the game runs (the launcher): Vulkan started if it isn't yet, then one frame of the overlay alone presented
// (a cleared image with the overlay's screen on top). False: no device or no overlay.
bool present_ui_frame();
uint64_t gpu_vram_bytes();
void gpu_sync_and_trim();
bool debug_snapshots_pending();  // NX_SNAP_*: this submit recorded snapshots (it is then waited for)

// nvn_draw.cpp: replays one draw-related command; ends the render pass it may have open when asked.
struct Targets {
    uint64_t colors[8] = {};
    uint32_t color_count = 0;
    uint64_t depth = 0;
    TargetViews views;  // level and layer of each (index 8: depth)
};
// Field by field: a memcmp also compared the padding after color_count, which a copy need not keep.
inline bool targets_same(const Targets& a, const Targets& b) {
    if (a.color_count != b.color_count || a.depth != b.depth) return false;
    for (uint32_t k = 0; k < 9; k++) {
        if (k < 8 && a.colors[k] != b.colors[k]) return false;
        if (a.views.level[k] != b.views.level[k] || a.views.layer[k] != b.views.layer[k] ||
            a.views.format[k] != b.views.format[k])
            return false;
    }
    return true;
}
void draw_begin_submit();
void draw_append_submit();
bool draw_has_write_backs();
void draw_end_submit();  // after the GPU finished the submit
void draw_log_stats();
void draw_command(VkCommandBuffer cb, const Cmd& c, const CmdList& list, const Targets& targets);
// reason (counted in the `nvn passes ended` log): 0 submit end, 1 draw, 2 dispatch, 3 clear of other targets,
// 4 clear larger than the pass, 5 copy, 6 snapshot, 7 SetRenderTargets (NX_TARGETS_BREAK).
void draw_end_rendering(VkCommandBuffer cb, int reason = 0);  // before transfers (clears, copies, present) and at the end
// ClearColor / ClearDepthStencil inside the render pass of the current targets (nvn_draw.cpp).
void draw_clear(VkCommandBuffer cb, const Targets& targets, const Cmd& c);  // nvn_clears.cpp
// nvn_clears.cpp: clears pending as the next pass's loadOps; nvn_draw.cpp: the open pass, for it.
bool clears_pending_image(const GpuImage* img);
bool clears_pending_other(const Targets& t);
uint32_t clears_apply(const Targets& t, VkRenderingAttachmentInfo* colors, VkRenderingAttachmentInfo& depth,
                      VkRenderingAttachmentInfo& stencil);
void clears_flush(VkCommandBuffer cb);  // outside a pass: the pending clears in a pass of their own
void clears_begin_submit();
void clears_log();
bool pass_open();  // a render pass is being recorded
// Render pass and framebuffer objects instead of dynamic rendering (nvn_renderpass.cpp, NX_RENDER_PASS_OBJECTS).
bool render_pass_objects();
VkFormat unused_slot_format();  // a pipeline's format for a colour slot with no image
VkRenderPass compatible_render_pass(uint32_t count, const VkFormat* colors, VkFormat depth);
void begin_render_pass(VkCommandBuffer cb, uint32_t count, const VkFormat* formats,
                       const VkRenderingAttachmentInfo* colors, VkFormat depth_format,
                       const VkRenderingAttachmentInfo& depth, const VkRenderingAttachmentInfo& stencil,
                       VkExtent2D extent);
void forget_framebuffers(VkImageView view);
void render_pass_log();
void pass_end_only(VkCommandBuffer cb, int reason);  // draw_end_rendering without the pending clears
bool pass_open_on(const Targets& t);
VkExtent2D pass_extent();
void pass_begin(VkCommandBuffer cb, const Targets& t);
void pass_mark_written(uint32_t bits);
// nvn_mask_clear.cpp: colour target `slot` of the open pass on `t` cleared to `rgba` in `rect`, only the channels in
// `mask` (bit 0 r .. 3 a) written, by a fullscreen draw. False (nothing recorded) for integer targets or no pipeline.
bool mask_clear(VkCommandBuffer cb, const Targets& t, uint32_t slot, uint32_t mask, const float rgba[4],
                const VkRect2D& rect);
// nvn_replay.cpp: a command list into `cb` (`depth`: CallList nesting).
void replay_list(VkCommandBuffer cb, Targets& st, const CmdList& list, int depth);
std::shared_ptr<CmdList> submit_command_list(uint64_t handle);  // command_list(), once per handle per submit
void submit_lists_reset();  // at each submit's start (draw_begin_submit)

void replay_copy(VkCommandBuffer cb, const Cmd& c, const CmdList& list);  // nvn_copy.cpp: texture copies
void replay_clear_texture(VkCommandBuffer cb, const Cmd& c, const CmdList& list);
void replay_copy_buf_to_tex(VkCommandBuffer cb, const Cmd& c, const CmdList& list);
void copy_set_row_stride(uint64_t stride);
void copy_set_image_stride(uint64_t stride);
void forget_image_views(const GpuImage& img);
// nvn_debug.cpp: NX_SNAP_DRAWS mid-frame snapshots of colour target 0.
bool debug_snap_wanted(uint64_t draw);
// nvn_debug.cpp: NX_ZERO_DRAWS, shader pairs whose draws produce no pixel.
bool zero_draws_on();
void zero_draws_begin_submit(VkCommandBuffer cb);
bool zero_draws_begin(VkCommandBuffer cb, const std::string& label);
void zero_draws_end(VkCommandBuffer cb);
void zero_draws_collect();
void zero_draws_log();
void frame_sig_flush(uint64_t presents);  // NX_FRAME_SIG=1: the frame's draw signature, logged (nvn_draw_trace.cpp)
void debug_snapshot(VkCommandBuffer cb, GpuImage& img, uint64_t draw);
void debug_snapshots_write();  // nvn_pipeline.cpp: before an image is freed

// nvn_debug.cpp: GPU time per render pass (NX_GPU_PROFILE=1).
bool gpu_profile_on();  // NX_GPU_PROFILE=1: per-pass labels, every submit waited for (nvn_debug.cpp)
// NX_GPU_PROFILE=3: the GPU's busy time per frame without waits, from per-part timestamps (nvn_gpu_busy.cpp).
// The janitor thread (nvn_janitor.cpp, NX_JANITOR): pool resets of retired slots, off the replay thread.
bool janitor_on();
void janitor_run(std::function<void()> job);
void janitor_wait(const std::atomic<bool>& done);
bool gpu_busy_on();
void gpu_busy_part_begin(uint32_t slot, uint32_t part, VkCommandBuffer cb);
void gpu_busy_part_end(uint32_t slot, uint32_t part, VkCommandBuffer cb);
void gpu_busy_retired(uint32_t slot, uint32_t queued);
void gpu_busy_log(uint64_t frames);
void gpu_profile_begin(VkCommandBuffer cb);
void gpu_profile_mark(VkCommandBuffer cb, const std::string& label);
void gpu_profile_collect();
void gpu_profile_log(uint64_t frames);

namespace replay {
void dedup_reset();  // nvn_dedup.cpp
bool written_separate();         // nvn_written.cpp (nvn_draw_state.h)
uint64_t written_bind_count();   // nvn_written.cpp: written_bind calls so far (a dispatch bound storage it writes)
bool written_has_pending();      // nvn_written.cpp: true only while the current submit has pending written ranges
void trace_nan_write_back(const uint8_t* from, const uint8_t* to, uint64_t size);  // nvn_draw_trace.cpp
}

}  // namespace nx::nvn
