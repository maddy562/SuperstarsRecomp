// The overlay's state, input queue, metrics and per-frame ImGui work (see overlay.h). The menu's tabs are in
// overlay_menu.cpp, the drawing in overlay_vk.cpp.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string_view>
static inline std::filesystem::path nx_u8path(std::string_view s) { return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "imgui.h"

#include <nx/runtime.h>

#include "overlay/overlay_internal.h"
#include "overlay/overlay_ui.h"
#include "crash_recovery.h"
#include "discord_rpc.h"
#include "lobby_client.h"
#include "nextendo_client.h"
#include "nvn/nvn_shader_prepare.h"

namespace nx::nvn {
bool present_ui_frame();
}

namespace nx::overlay {

namespace {

struct Event {
    enum Kind { KeyEv, Move, Button, Wheel, Text } kind;
    int raw = 0;
    Key key = KeyNone;
    bool down = false;
    float x = 0, y = 0;
    uint32_t ch = 0;
};

std::mutex g_lock;  // g_events, g_pending, g_host
std::vector<Event> g_events;
Host g_host;
bool g_has_pending = false;
Settings g_pending;   // from the platform (sync), taken by the next frame
Settings g_settings;  // the presenting thread's copy
std::atomic<int> g_pending_online_mode{-1};
std::string g_private_ip_snapshot;  // guarded by g_lock
std::atomic<bool> g_open{false};
std::atomic<ScreenFn> g_screen{nullptr};  // a full-window screen under the menu (the launcher), or none
std::atomic<bool> g_swkbd_active{false};
std::mutex g_swkbd_mu;
std::condition_variable g_swkbd_cv;
struct SwkbdState {
    bool done = false;
    bool confirmed = false;
    bool focus_input = false;
    bool shift = false;
    bool last_vkbd_mode = false;
    std::string title = "Text Input";
    char buf[512]{};
    size_t max_chars = 32;
    uint64_t last_frame_ns = 0;
} g_swkbd;
std::atomic<bool> g_user_select_active{false};
std::mutex g_user_select_mu;
std::condition_variable g_user_select_cv;
struct UserSelectState {
    bool done = false;
    bool focus_window = false;
    bool allow_create = true;
    UserSelectAction action = UserSelectAction::Cancel;
    std::vector<UserSelectEntry> users;
    uint64_t selected_lo = 0;
    uint64_t selected_hi = 0;
    uint64_t last_frame_ns = 0;
} g_user_select;
std::atomic<uint64_t> g_drain_buttons{0};
// Input goes to the overlay: the menu is open, a screen is shown, the software keyboard or profile selector is active, or crash recovery / shader prep is running.
bool taking_input() {
    return g_open || g_screen.load() || g_swkbd_active.load() || g_user_select_active.load() || progress_wanted() ||
           crash_recovery::has_pending_crash();
}
std::atomic<bool> g_metrics{false};
std::atomic<int> g_input_frames{0};  // frames to run after input while closed (hover/close animations)
std::atomic<bool> g_fading{false};   // the menu is still fading out

// The pad as the player holds it (before filter_pad clears it), for navigation and live controller preview.
std::atomic<uint64_t> g_pad_buttons{0};
std::atomic<int32_t> g_pad_lx{0}, g_pad_ly{0}, g_pad_rx{0}, g_pad_ry{0};
std::atomic<int> g_pad_capture_slot{-1};
std::atomic<int> g_pad_capture_action{-1};
std::atomic<int> g_pad_captured_phys{-1};
std::atomic<int> g_tab_request{-1};
uint64_t g_previous_buttons = 0;

int g_capture = -1;  // keyboard binding being captured
int g_tab = 0;

// Present intervals for the metrics panel (as platform_win.cpp's overlay).
constexpr size_t kHistory = 300;
std::mutex g_metrics_lock;
std::array<double, kHistory> g_intervals{};
size_t g_next = 0, g_count = 0;
uint64_t g_previous_ns = 0;
std::atomic<int> g_game_interval{1};
std::atomic<double> g_game_speed{100.0};
std::atomic<bool> g_speedrun_armed{false};
std::atomic<bool> g_speedrun_in_course{false};
std::atomic<bool> g_speedrun_finished{false};
std::atomic<bool> g_speedrun_exiting{false};
std::atomic<uint64_t> g_speedrun_igt_ns{0};
std::atomic<uint64_t> g_speedrun_rta_ns{0};
std::atomic<uint64_t> g_speedrun_finish_ns{0};
std::atomic<uint64_t> g_speedrun_exit_ns{0};
std::mutex g_speedrun_meta_mu;
std::string g_speedrun_world = "Unknown World";
std::string g_speedrun_course = "Unknown Course";

ImGuiKey imgui_key(Key k) {
    switch (k) {
        case KeyTab: return ImGuiKey_Tab;
        case KeyLeft: return ImGuiKey_LeftArrow;
        case KeyRight: return ImGuiKey_RightArrow;
        case KeyUp: return ImGuiKey_UpArrow;
        case KeyDown: return ImGuiKey_DownArrow;
        case KeyPageUp: return ImGuiKey_PageUp;
        case KeyPageDown: return ImGuiKey_PageDown;
        case KeyHome: return ImGuiKey_Home;
        case KeyEnd: return ImGuiKey_End;
        case KeyEnter: return ImGuiKey_Enter;
        case KeyEscape: return ImGuiKey_Escape;
        case KeyBackspace: return ImGuiKey_Backspace;
        case KeyDelete: return ImGuiKey_Delete;
        case KeySpace: return ImGuiKey_Space;
        case KeyShift: return ImGuiKey_LeftShift;
        case KeyCtrl: return ImGuiKey_LeftCtrl;
        default: return ImGuiKey_None;
    }
}

void push(const Event& e) {
    std::lock_guard lk(g_lock);
    if (g_events.size() < 4096) g_events.push_back(e);
}

// The metrics panel: a small card in the chosen corner, in the menu's colours. Savage Wind's performance overlay
// (menu.mm perf_overlay_draw) is the model: names in colour, values beside them, the frame times as a graph.
void draw_metrics(float height) {
    std::array<float, kHistory> samples{};
    size_t count = 0;
    {
        std::lock_guard lk(g_metrics_lock);
        count = g_count;
        size_t start = (g_next + kHistory - count) % kHistory;
        for (size_t i = 0; i < count; ++i) samples[i] = float(g_intervals[(start + i) % kHistory]);
    }
    double sum = 0;
    size_t recent = std::min<size_t>(count, 60);
    for (size_t i = count - recent; i < count; ++i) sum += samples[i];
    double fps = sum > 0 ? double(recent) * 1000.0 / sum : 0.0;
    double low = 0;
    if (count) {
        std::vector<float> slow(samples.begin(), samples.begin() + long(count));
        std::sort(slow.begin(), slow.end(), std::greater<float>());
        size_t n = std::max<size_t>(1, (count + 99) / 100);
        double s = 0;
        for (size_t i = 0; i < n; ++i) s += slow[i];
        if (s > 0) low = double(n) * 1000.0 / s;
    }
    const int interval = std::max(1, g_game_interval.load());
    const double speed = g_game_speed.load(std::memory_order_relaxed);
    const double target = 60.0 / double(interval);
    const Settings& st = g_settings;
    const float k = std::clamp(height / 1080.0f, 0.5f, 3.0f);
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    const float m = 16 * k;
    const int pos = std::clamp(st.overlay_position, 0, 3);
    const ImVec2 at{pos & 1 ? size.x - m : m, pos & 2 ? size.y - m : m};
    ImGui::SetNextWindowPos(at, ImGuiCond_Always, {pos & 1 ? 1.0f : 0.0f, pos & 2 ? 1.0f : 0.0f});
    const ui::Theme& th = ui::theme();
    ImVec4 bg = ImGui::ColorConvertU32ToFloat4(th.panel);
    bg.w = 0.82f;
    ImGui::PushStyleColor(ImGuiCol_WindowBg, bg);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16 * k, 12 * k));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12 * k);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(12 * k, 3 * k));
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(6 * k, 1 * k));
    const ImGuiWindowFlags f = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                               ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
                               ImGuiWindowFlags_NoSavedSettings;
    if (ImGui::Begin("##metrics", nullptr, f)) {
        constexpr float kScale = 0.74f;
        ImGui::SetWindowFontScale(kScale);
        // green at the target frame rate, amber a little under it, red well under (MangoHud colours its numbers so)
        const auto rate = [&](double v) {
            return ImGui::ColorConvertU32ToFloat4(v >= target * 0.95 ? th.good : v >= target * 0.75 ? th.warn : th.bad);
        };
        const ImVec4 name_c = ImGui::ColorConvertU32ToFloat4(th.accent2), plain = ImGui::ColorConvertU32ToFloat4(th.text);
        const auto line = [&](const char* name, const ImVec4& colour, const char* fmt, double v, const char* unit) {
            ImGui::TableNextColumn();
            ImGui::TextColored(name_c, "%s", name);
            ImGui::TableNextColumn();
            ImGui::PushFont(ui::title());  // (the numbers in the heavier face, at the body size)
            ImGui::SetWindowFontScale(kScale * 40.0f / 72.0f);
            ImGui::TextColored(colour, fmt, v);
            ImGui::PopFont();
            ImGui::SetWindowFontScale(kScale);
            if (*unit) {
                ImGui::SameLine(0, 5 * k);
                ImGui::TextDisabled("%s", unit);
            }
        };
        if (ImGui::BeginTable("##m", 2, ImGuiTableFlags_SizingFixedFit)) {
            if (st.metric_fps) line("FPS", rate(fps), "%.0f", fps, "");
            if (st.metric_fps && fps > 0) line("Frame", plain, "%.1f", 1000.0 / fps, "ms");
            if (st.metric_one_percent_low) line("1% low", rate(low), "%.0f", low, "FPS");
            if (st.metric_game_speed) line("Speed", speed >= 97 ? plain : ImGui::ColorConvertU32ToFloat4(th.warn), "%.0f", speed, "%");
            ImGui::EndTable();
        }
        if (st.metric_frametime_graph && count > 1) {  // the frame times, 0-50 ms, with lines at 16.7 and 33.3 ms
            ImGui::Dummy(ImVec2(0, 2 * k));
            const ImVec2 p = ImGui::GetCursorScreenPos(), gs(300 * k, 64 * k);
            ImGui::Dummy(gs);
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(p, ImVec2(p.x + gs.x, p.y + gs.y), IM_COL32(255, 255, 255, 12), 6 * k);
            const auto y_of = [&](float ms) { return p.y + gs.y - std::clamp(ms / 50.0f, 0.0f, 1.0f) * gs.y; };
            for (float ms : {16.7f, 33.3f})
                dl->AddLine(ImVec2(p.x, y_of(ms)), ImVec2(p.x + gs.x, y_of(ms)), IM_COL32(255, 255, 255, 36), 1.0f);
            const float dx = gs.x / float(kHistory - 1);
            const float x0 = p.x + gs.x - dx * float(count - 1);
            std::array<ImVec2, kHistory> pts;
            const float late = 17.5f * float(interval);
            for (size_t i = 0; i < count; ++i) {
                const float x = x0 + dx * float(i), y = y_of(samples[i]);
                pts[i] = ImVec2(x, y);
                const ImU32 c = samples[i] > 33.4f ? (th.bad & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 120)
                                : samples[i] > late ? (th.warn & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 90)
                                                    : (th.accent & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 34);
                dl->AddRectFilled(ImVec2(x, y), ImVec2(x + dx + 0.5f, p.y + gs.y), c);
            }
            dl->AddPolyline(pts.data(), int(count), (th.accent & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 230), 0, std::max(1.0f, 1.5f * k));
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(4);
    ImGui::PopStyleColor();
}

bool speedrun_timer_wanted() {
    return g_settings.speedrun_timer &&
           (g_speedrun_in_course.load(std::memory_order_relaxed) || g_speedrun_exiting.load(std::memory_order_relaxed)) &&
           !nextendo::status().enabled;
}

void format_speedrun_time(uint64_t ns, char* buf, size_t n) {
    const uint64_t total_ms = ns / 1'000'000ull;
    const uint64_t ms = total_ms % 1000ull;
    const uint64_t total_s = total_ms / 1000ull;
    const uint64_t s = total_s % 60ull;
    const uint64_t total_m = total_s / 60ull;
    const uint64_t m = total_m % 60ull;
    const uint64_t h = total_m / 60ull;
    if (h > 0) std::snprintf(buf, n, "%llu:%02llu:%02llu.%03llu", (unsigned long long)h, (unsigned long long)m, (unsigned long long)s, (unsigned long long)ms);
    else std::snprintf(buf, n, "%02llu:%02llu.%03llu", (unsigned long long)m, (unsigned long long)s, (unsigned long long)ms);
}

void draw_speedrun_timer(float height) {
    const Settings& st = g_settings;
    const bool exiting = g_speedrun_exiting.load(std::memory_order_relaxed);
    const bool finished = g_speedrun_finished.load(std::memory_order_relaxed);
    const uint64_t now = plat::monotonic_ns();
    constexpr float kSizeMul[4] = {0.78f, 1.0f, 1.30f, 1.65f};
    const float sz_mul = kSizeMul[std::clamp(st.speedrun_timer_size, 0, 3)];
    const float base_k = std::clamp(height / 1080.0f, 0.5f, 3.0f);
    const float k = base_k * sz_mul;
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    const float m = 18 * base_k;
    const int pos = std::clamp(st.speedrun_timer_position, 0, 5);
    const int col = pos % 3;
    const int row = pos / 3;
    const float px = col == 0 ? m : col == 1 ? size.x * 0.5f : size.x - m;
    float py = row == 0 ? m : size.y - m;
    const float ax = col == 0 ? 0.0f : col == 1 ? 0.5f : 1.0f;
    const float ay = row == 0 ? 0.0f : 1.0f;

    if (exiting) {
        const double t = double(now - g_speedrun_exit_ns.load(std::memory_order_relaxed)) / 550'000'000.0;
        if (t >= 1.0) {
            g_speedrun_exiting.store(false, std::memory_order_relaxed);
            g_speedrun_finished.store(false, std::memory_order_relaxed);
            return;
        }
        const float ft = float(t);
        const float dip = 18.0f * k;
        if (ft < 0.25f) {
            py += dip * std::sin((ft / 0.25f) * 1.5707963f);
        } else {
            const float u = (ft - 0.25f) / 0.75f;
            const float ease = u * u * u;
            const float fly_to = -(py + 180.0f * k);
            py += dip + (fly_to - dip) * ease;
        }
    } else if (finished) {
        const uint64_t elapsed_ms = (now - g_speedrun_finish_ns.load(std::memory_order_relaxed)) / 1'000'000ull;
        if (((elapsed_ms / 350ull) % 2ull) == 1ull) return;
    }

    static constexpr ImU32 kTimerColors[6] = {
        IM_COL32(255, 255, 255, 255),  // White
        IM_COL32(255, 224, 92, 255),   // Gold
        IM_COL32(118, 234, 255, 255),  // Cyan
        IM_COL32(130, 245, 138, 255),  // Green
        IM_COL32(255, 110, 110, 255),  // Red
        IM_COL32(255, 148, 218, 255),  // Pink
    };
    const ImU32 num_col = kTimerColors[std::clamp(st.speedrun_timer_color, 0, 5)];
    ImGui::SetNextWindowPos({px, py}, ImGuiCond_Always, {ax, ay});

    if (finished) {
        ImGui::PushStyleColor(ImGuiCol_WindowBg, IM_COL32(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_Border, IM_COL32(0, 0, 0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4 * k, 2 * k));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 4 * k));
    } else {
        // Mario Wonder UI aesthetic: deep plum-navy pill, warm golden border, crisp shadowed tabular numerals.
        ImGui::PushStyleColor(ImGuiCol_WindowBg, IM_COL32(22, 18, 36, 222));
        ImGui::PushStyleColor(ImGuiCol_Border, IM_COL32(255, 214, 58, 245));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18 * k, 11 * k));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 18 * k);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, std::max(1.5f, 2.5f * k));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(10 * k, 4 * k));
    }
    const ImGuiWindowFlags f = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                               ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
                               ImGuiWindowFlags_NoSavedSettings |
                               (finished ? ImGuiWindowFlags_NoBackground : 0);
    if (ImGui::Begin("##speedrun_timer", nullptr, f)) {
        const int mode = std::clamp(st.speedrun_timer_mode, 0, 2);
        const uint64_t igt = g_speedrun_igt_ns.load(std::memory_order_relaxed);
        const uint64_t rta = g_speedrun_rta_ns.load(std::memory_order_relaxed);
        const float num_fs = ImGui::GetFontSize() * 1.18f * sz_mul;
        const float tag_fs = ImGui::GetFontSize() * 0.72f * sz_mul;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const auto draw_row = [&](const char* tag, uint64_t ns, ImU32 tag_col) {
            char buf[32];
            format_speedrun_time(ns, buf, sizeof buf);
            const ImVec2 num_sz = ui::title()->CalcTextSizeA(num_fs, FLT_MAX, 0, buf);
            if (finished) {
                const ImVec2 p = ImGui::GetCursorScreenPos();
                ImGui::Dummy(num_sz);
                dl->AddText(ui::title(), num_fs, ImVec2(p.x + 2.5f * k, p.y + 2.5f * k), IM_COL32(8, 6, 14, 240), buf);
                dl->AddText(ui::title(), num_fs, p, num_col, buf);
                return;
            }
            const ImVec2 tag_sz = ui::body()->CalcTextSizeA(tag_fs, FLT_MAX, 0, tag);
            const float row_h = std::max(tag_sz.y, num_sz.y);
            const float tag_w = 38 * k;
            const ImVec2 p = ImGui::GetCursorScreenPos();
            ImGui::Dummy(ImVec2(tag_w + 8 * k + num_sz.x, row_h));
            const ImVec2 tp{p.x, p.y + (row_h - tag_sz.y) * 0.55f};
            const ImVec2 np{p.x + tag_w + 8 * k, p.y + (row_h - num_sz.y) * 0.5f};
            dl->AddText(ui::body(), tag_fs, ImVec2(tp.x + 1.5f * k, tp.y + 1.5f * k), IM_COL32(8, 6, 14, 210), tag);
            dl->AddText(ui::body(), tag_fs, tp, tag_col, tag);
            dl->AddText(ui::title(), num_fs, ImVec2(np.x + 2.0f * k, np.y + 2.0f * k), IM_COL32(8, 6, 14, 230), buf);
            dl->AddText(ui::title(), num_fs, np, num_col, buf);
        };
        if (mode == 0 || mode == 2) draw_row("IGT", igt, IM_COL32(255, 222, 89, 255));
        if (mode == 1 || mode == 2) draw_row("RTA", rta, IM_COL32(138, 228, 255, 255));
    }
    ImGui::End();
    ImGui::PopStyleVar(4);
    ImGui::PopStyleColor(2);
}

// Controller navigation: the pad (Nintendo button meanings) as ImGui's gamepad keys. A confirms, B cancels.
void feed_pad(ImGuiIO& io) {
    const bool open = taking_input();  // (closed and fading out: the menu takes no input)
    uint64_t b = open ? g_pad_buttons.load() : 0;
    int32_t lx = open ? g_pad_lx.load() : 0, ly = open ? g_pad_ly.load() : 0;
    struct Map {
        uint64_t bit;
        ImGuiKey key;
    };
    static const Map map[] = {
        {plat::kA, ImGuiKey_GamepadFaceDown},     {plat::kB, ImGuiKey_GamepadFaceRight},
        {plat::kX, ImGuiKey_GamepadFaceUp},       {plat::kY, ImGuiKey_GamepadFaceLeft},
        {plat::kLeft, ImGuiKey_GamepadDpadLeft},  {plat::kRight, ImGuiKey_GamepadDpadRight},
        {plat::kUp, ImGuiKey_GamepadDpadUp},      {plat::kDown, ImGuiKey_GamepadDpadDown},
        {plat::kZL, ImGuiKey_GamepadL2},          {plat::kZR, ImGuiKey_GamepadR2},
    };
    for (const Map& m : map) io.AddKeyEvent(m.key, (b & m.bit) != 0);
    auto axis = [&](ImGuiKey neg, ImGuiKey posk, int32_t v) {
        float f = float(v) / float(plat::kStickMax);
        io.AddKeyAnalogEvent(neg, f < -0.3f, f < 0 ? -f : 0.0f);
        io.AddKeyAnalogEvent(posk, f > 0.3f, f > 0 ? f : 0.0f);
    };
    axis(ImGuiKey_GamepadLStickLeft, ImGuiKey_GamepadLStickRight, lx);
    axis(ImGuiKey_GamepadLStickDown, ImGuiKey_GamepadLStickUp, ly);  // Horizon: up is positive
}

}  // namespace

bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NX_IMGUI_MENU");
        return !(e && e[0] == '0');
    }();
    return on;
}

std::string g_game_version;

int menu_language() { return std::clamp(g_settings.language, 0, 13); }

int game_language() { return std::clamp(g_settings.game_language, 0, 17); }

void set_game_version(const std::string& version) { g_game_version = version; }

const std::string& game_version() { return g_game_version; }

void init(const Host& host, const Settings& s) {
    std::lock_guard lk(g_lock);
    g_host = host;
    g_pending = s, g_has_pending = true;
    g_private_ip_snapshot = s.private_ip;
    nvn::set_shader_precompile_enabled(s.shader_precompile);
    g_metrics = s.metrics_enabled;
    ui::set_theme(s.theme);
    discord::set_enabled(s.discord_rpc);
}

void sync(const Settings& s) {
    std::lock_guard lk(g_lock);
    g_pending = s, g_has_pending = true;
    g_private_ip_snapshot = s.private_ip;
    nvn::set_shader_precompile_enabled(s.shader_precompile);
    g_metrics = s.metrics_enabled;
    ui::set_theme(s.theme);
    discord::set_enabled(s.discord_rpc);
}

void settings_changed(bool persist) {
    g_metrics = g_settings.metrics_enabled;
    discord::set_enabled(g_settings.discord_rpc);
    nvn::set_shader_precompile_enabled(g_settings.shader_precompile);
    Host h;
    {
        std::lock_guard lk(g_lock);
        h = g_host;
        g_private_ip_snapshot = g_settings.private_ip;
    }
    if (h.apply) h.apply(g_settings, persist);
}

int aspect_ratio() { return std::clamp(g_settings.aspect_ratio, 0, 2); }

void set_aspect_ratio(int ratio) {
    const int clamped = std::clamp(ratio, 0, 2);
    if (clamped != g_settings.aspect_ratio) {
        adjust_window_size_for_aspect(clamped, g_settings.width, g_settings.height);
        g_settings.aspect_ratio = clamped;
    }
    settings_changed(true);
}

bool low_vram_profile() { return g_settings.low_vram_profile; }

void set_low_vram_profile(bool on) {
    g_settings.low_vram_profile = on;
    settings_changed(true);
}

bool shader_precompile() { return g_settings.shader_precompile; }

void set_shader_precompile(bool on) {
    g_settings.shader_precompile = on;
    nvn::set_shader_precompile_enabled(on);
    settings_changed(true);
}

void set_online_mode(int mode) {
    const int clamped = std::clamp(mode, 0, 1);
    std::string saved_ip;
    {
        std::lock_guard lk(g_lock);
        saved_ip = g_private_ip_snapshot;
    }
    if (clamped == 0) {
        nx::lobby::set_private_mode(false);
        nx::lobby::set_direct_peer("");
    } else {
        nx::lobby::leave_room();
        nx::lobby::set_private_mode(true);
        nx::lobby::set_direct_peer(saved_ip);
    }
    g_pending_online_mode.store(clamped, std::memory_order_release);
}

void set_theme_index(int index) {
    const int clamped = std::clamp(index, 0, ui::theme_count() - 1);
    ui::set_theme(clamped);
    g_settings.theme = clamped;
    settings_changed(true);
}

void key_event(int raw, Key key, bool down) {
    if (key == KeyEscape && down && progress_wanted()) {
        request_progress_cancel();
        return;
    }
    if (key == KeyF1 && down && g_capture < 0) {
        toggle();
        return;
    }
    if (!taking_input() && key != KeyNone) return;
    push({Event::KeyEv, raw, key, down});
}
bool capturing_key() { return g_capture >= 0 || g_pad_capture_action.load() >= 0; }
void capture_pad_button(int slot, int physical_button) {
    const int want_slot = g_pad_capture_slot.load();
    const int want_act = g_pad_capture_action.load();
    if (want_act < 0) return;
    if (want_slot >= 0 && slot != want_slot) return;
    g_pad_captured_phys.store(physical_button);
}
void live_pad_state(uint64_t& buttons, int32_t& lx, int32_t& ly, int32_t& rx, int32_t& ry) {
    buttons = g_pad_buttons.load();
    lx = g_pad_lx.load();
    ly = g_pad_ly.load();
    rx = g_pad_rx.load();
    ry = g_pad_ry.load();
}
void start_pad_capture(int slot, int action) {
    g_pad_captured_phys.store(-1);
    g_pad_capture_slot.store(slot);
    g_pad_capture_action.store(action);
}
void cancel_pad_capture() {
    g_pad_capture_action.store(-1);
    g_pad_capture_slot.store(-1);
    g_pad_captured_phys.store(-1);
}
bool pad_capture_active(int* slot, int* action) {
    const int a = g_pad_capture_action.load();
    if (slot) *slot = g_pad_capture_slot.load();
    if (action) *action = a;
    return a >= 0;
}
bool consume_pad_capture(int& out_slot, int& out_action, int& out_phys) {
    const int phys = g_pad_captured_phys.exchange(-1);
    if (phys < 0) return false;
    out_slot = g_pad_capture_slot.exchange(-1);
    out_action = g_pad_capture_action.exchange(-1);
    out_phys = phys;
    return out_action >= 0;
}
void mouse_move(float x, float y) {
    if (taking_input()) push({Event::Move, 0, KeyNone, false, x, y});
}
void mouse_button(int button, bool down) {
    if (taking_input()) push({Event::Button, button, KeyNone, down});
}
void mouse_wheel(float dy) {
    if (taking_input()) push({Event::Wheel, 0, KeyNone, false, 0, dy});
}
void text_input(uint32_t ch) {
    if (taking_input()) push({Event::Text, 0, KeyNone, false, 0, 0, ch});
}
void set_open(bool open, const char* why) {
    if (g_open.exchange(open) == open) return;
    g_input_frames = 30;
    log("overlay: menu %s (%s)", open ? "opened" : "closed", why);
}

void toggle() { set_open(!g_open.load(), "toggle"); }
void open_to_tab(int tab) {
    g_tab_request = std::clamp(tab, 0, std::max(0, menu_tab_count() - 1));
    set_open(true, "launcher");
}
bool is_open() { return g_open; }
bool wants_mouse() { return taking_input(); }
bool wants_keyboard() { return taking_input(); }
void set_screen(ScreenFn fn) {
    g_screen = fn;
    g_input_frames = 30;
}
bool screen_shown() { return g_screen.load() != nullptr; }
uint64_t pad_buttons() { return g_pad_buttons.load(); }

void filter_pad(plat::PadState& p) {
    if (!enabled()) return;
    g_pad_buttons = p.buttons, g_pad_lx = p.lx, g_pad_ly = p.ly, g_pad_rx = p.rx, g_pad_ry = p.ry;
    const uint64_t combo = plat::kPlus | plat::kMinus;
    bool combo_now = (p.buttons & combo) == combo, combo_before = (g_previous_buttons & combo) == combo;
    if (combo_now && !combo_before) toggle();
    if (g_open) {  // L / R switch tabs
        uint64_t pressed = p.buttons & ~g_previous_buttons;
        if (pressed & plat::kL) g_tab_request = (g_tab + menu_tab_count() - 1) % menu_tab_count();
        if (pressed & plat::kR) g_tab_request = (g_tab + 1) % menu_tab_count();
    }
    g_previous_buttons = p.buttons;
    if (taking_input() || combo_now) {
        p = plat::PadState{};
    } else if (uint64_t drain = g_drain_buttons.load(std::memory_order_relaxed)) {
        drain &= p.buttons;
        g_drain_buttons.store(drain, std::memory_order_relaxed);
        p.buttons &= ~drain;
    }
}

void presented(uint64_t now_ns) {
    std::lock_guard lk(g_metrics_lock);
    if (g_previous_ns && now_ns > g_previous_ns) {
        double ms = double(now_ns - g_previous_ns) / 1e6;
        if (ms > 0 && ms < 10000) {
            g_intervals[g_next] = ms;
            g_next = (g_next + 1) % kHistory;
            g_count = std::min(kHistory, g_count + 1);
        }
    }
    g_previous_ns = now_ns;
}

void game_interval(int interval) { g_game_interval = std::max(1, interval); }
void game_speed(double percent) { g_game_speed.store(std::clamp(percent, 0.0, 1000.0), std::memory_order_relaxed); }

void speedrun_set_course(bool in_course, const char* world_name, const char* course_name) {
    if (in_course) {
        {
            std::lock_guard<std::mutex> lk(g_speedrun_meta_mu);
            if (world_name && *world_name) g_speedrun_world = world_name;
            if (course_name && *course_name) g_speedrun_course = course_name;
        }
        g_speedrun_igt_ns.store(0, std::memory_order_relaxed);
        g_speedrun_rta_ns.store(0, std::memory_order_relaxed);
        g_speedrun_finished.store(false, std::memory_order_relaxed);
        g_speedrun_exiting.store(false, std::memory_order_relaxed);
        g_speedrun_in_course.store(false, std::memory_order_relaxed);
        g_speedrun_armed.store(true, std::memory_order_relaxed);
    } else {
        g_speedrun_armed.store(false, std::memory_order_relaxed);
        if (g_speedrun_in_course.exchange(false, std::memory_order_relaxed) && g_settings.speedrun_timer &&
            !nextendo::status().enabled) {
            g_speedrun_exit_ns.store(plat::monotonic_ns(), std::memory_order_relaxed);
            g_speedrun_exiting.store(true, std::memory_order_relaxed);
        } else if (!g_speedrun_exiting.load(std::memory_order_relaxed)) {
            g_speedrun_finished.store(false, std::memory_order_relaxed);
        }
    }
}

void speedrun_reset_course() {
    g_speedrun_igt_ns.store(0, std::memory_order_relaxed);
    g_speedrun_rta_ns.store(0, std::memory_order_relaxed);
    g_speedrun_finished.store(false, std::memory_order_relaxed);
    g_speedrun_exiting.store(false, std::memory_order_relaxed);
    g_speedrun_in_course.store(false, std::memory_order_relaxed);
    g_speedrun_armed.store(true, std::memory_order_relaxed);
}

void speedrun_begin_play() {
    if (!g_speedrun_armed.exchange(false, std::memory_order_relaxed)) return;
    g_speedrun_igt_ns.store(0, std::memory_order_relaxed);
    g_speedrun_rta_ns.store(0, std::memory_order_relaxed);
    g_speedrun_finished.store(false, std::memory_order_relaxed);
    g_speedrun_in_course.store(true, std::memory_order_relaxed);
}

bool speedrun_is_armed() { return g_speedrun_armed.load(std::memory_order_relaxed); }

void speedrun_finish_course() {
    if (!g_speedrun_in_course.load(std::memory_order_relaxed)) return;
    if (g_speedrun_finished.exchange(true, std::memory_order_relaxed)) return;
    g_speedrun_finish_ns.store(plat::monotonic_ns(), std::memory_order_relaxed);
    if (!g_settings.speedrun_timer || nextendo::status().enabled) return;

    std::string world, course;
    {
        std::lock_guard<std::mutex> lk(g_speedrun_meta_mu);
        world = g_speedrun_world;
        course = g_speedrun_course;
    }
    const double igt_s = double(g_speedrun_igt_ns.load(std::memory_order_relaxed)) * 1e-9;
    const double rta_s = double(g_speedrun_rta_ns.load(std::memory_order_relaxed)) * 1e-9;
    const int mode = std::clamp(g_settings.speedrun_timer_mode, 0, 2);
    char line[256];
    if (mode == 0) {
        std::snprintf(line, sizeof line, "%s: %s - %.3fs\n", world.c_str(), course.c_str(), igt_s);
    } else if (mode == 1) {
        std::snprintf(line, sizeof line, "%s: %s - %.3fs\n", world.c_str(), course.c_str(), rta_s);
    } else {
        std::snprintf(line, sizeof line, "%s: %s - IGT %.3fs | RTA %.3fs\n", world.c_str(), course.c_str(), igt_s, rta_s);
    }
    const std::string& root = plat::data_root();
    if (!root.empty()) {
        std::ofstream f(nx_u8path(root) / "speedrun_times.txt", std::ios::app);
        if (f) f << line;
    }
    nx::log("speedrun: %s", line);
}

void speedrun_tick(double game_seconds, double wall_seconds, bool game_paused) {
    if (!g_speedrun_in_course.load(std::memory_order_relaxed)) return;
    if (g_speedrun_finished.load(std::memory_order_relaxed)) return;
    if (!g_settings.speedrun_timer || nextendo::status().enabled) return;
    if (wall_seconds > 0.0) {
        const uint64_t add = uint64_t(wall_seconds * 1e9);
        g_speedrun_rta_ns.fetch_add(add, std::memory_order_relaxed);
    }
    if (!g_open && !game_paused && game_seconds > 0.0) {
        const uint64_t add = uint64_t(game_seconds * 1e9);
        g_speedrun_igt_ns.fetch_add(add, std::memory_order_relaxed);
    }
}

bool frame_wanted() {
    return g_open || g_screen.load() || g_swkbd_active.load() || g_user_select_active.load() ||
           crash_recovery::has_pending_crash() || g_metrics || speedrun_timer_wanted() || g_input_frames > 0 ||
           g_fading || progress_wanted() || ui::notices_active();
}

void draw_crash_modal(float h) {
    if (!crash_recovery::has_pending_crash()) return;
    const crash_recovery::CrashReportInfo info = crash_recovery::pending_crash_info();
    const std::vector<crash_recovery::SaveBackupInfo> backups = crash_recovery::list_save_backups();
    const bool pt = (menu_language() == 13);
    const ImGuiIO& io = ImGui::GetIO();
    const float sc = std::clamp(h / 720.0f, 0.75f, 4.0f);

    static bool prev_active = false;
    static uint64_t prev_pad = 0;
    static double restore_armed_at = -10.0;
    const bool appearing = !prev_active;
    const uint64_t pad_now = g_pad_buttons.load();
    if (appearing) {
        prev_pad = pad_now;
        restore_armed_at = -10.0;
        ImGui::SetNextWindowFocus();
    }
    prev_active = true;
    const uint64_t pad_pressed = pad_now & ~prev_pad;
    prev_pad = pad_now;

    ImGui::GetBackgroundDrawList()->AddRectFilled({0, 0}, io.DisplaySize, IM_COL32(4, 2, 10, 185));
    ImGui::SetNextWindowPos({io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f}, ImGuiCond_Always, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({std::min(620.0f * sc, io.DisplaySize.x * 0.9f), 0.0f}, ImGuiCond_Always);
    const ImGuiWindowFlags wf = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                ImGuiWindowFlags_NoSavedSettings;
    const char* win_title = pt ? "Recuperação da Sessão Anterior###crash_recovery"
                               : "Previous Session Recovery###crash_recovery";
    bool dismiss = false;
    if (ImGui::Begin(win_title, nullptr, wf)) {
        ImGui::Spacing();
        ImGui::TextWrapped("%s", pt
            ? "O jogo fechou inesperadamente na última vez. Um relatório limpo (sem seu nome de usuário nos caminhos) foi salvo automaticamente."
            : "The game closed unexpectedly last time. A sanitized diagnostic report (with user paths redacted) was saved automatically.");
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        ImGui::Text("%s: %s", pt ? "Versão" : "Version", info.version.c_str());
        ImGui::Text("GPU: %s", info.gpu.c_str());
        ImGui::Text("%s: %s", pt ? "Último Minigame / NRO" : "Last Minigame / NRO", info.active_nro.c_str());
        ImGui::TextWrapped("%s: %s", pt ? "Motivo detectado" : "Detected reason", info.reason.c_str());
        ImGui::Spacing();

        const float full_w = -1.0f;
        if (ImGui::Button(pt ? "Reportar no GitHub (1 clique)" : "Report on GitHub (1-click)", {full_w, 0})) {
            ImGui::SetClipboardText(info.markdown_body.c_str());
            plat::open_folder(info.github_url);
            ui::notify(pt ? "Issue aberta! Use Ctrl+V para colar o log completo"
                          : "GitHub opened! Press Ctrl+V to paste the full log");
        }
        if (ImGui::Button(pt ? "Mostrar arquivo do log" : "Show log report file", {full_w, 0})) {
            plat::reveal_file(info.report_path);
        }
        if (ImGui::Button(pt ? "Copiar relatório completo" : "Copy full report", {full_w, 0})) {
            ImGui::SetClipboardText(info.markdown_body.c_str());
            ui::notify(pt ? "Relatório completo copiado!" : "Full report copied!");
        }
        if (!backups.empty()) {
            const bool armed = (ImGui::GetTime() - restore_armed_at) < 4.0;
            std::string btn_label;
            if (armed) {
                btn_label = pt ? "Clique de novo para confirmar restauração"
                               : "Click again to confirm save restore";
            } else {
                btn_label = (pt ? "Restaurar último save (" : "Restore latest save (") +
                            backups[0].display_time + ")";
            }
            if (ImGui::Button(btn_label.c_str(), {full_w, 0})) {
                if (armed) {
                    std::string err;
                    if (crash_recovery::restore_save_backup(backups[0].id, err)) {
                        ui::notify(pt ? "Backup restaurado! Carregando save recuperado."
                                      : "Save backup restored! Loading recovered save.");
                        restore_armed_at = -10.0;
                    } else {
                        ui::notify(err.empty() ? "Restore failed" : err.c_str());
                    }
                } else {
                    restore_armed_at = ImGui::GetTime();
                }
            }
        }
        ImGui::Spacing();
        if (ImGui::Button(pt ? "Continuar para o jogo" : "Continue to game", {full_w, 0})) {
            dismiss = true;
        }
        if (appearing) ImGui::SetItemDefaultFocus();
        if (ImGui::IsKeyPressed(ImGuiKey_Escape) || (pad_pressed & plat::kB)) {
            dismiss = true;
        }
        ImGui::Spacing();
    }
    ImGui::End();
    if (dismiss) {
        prev_active = false;
        crash_recovery::dismiss_pending_crash();
    }
}

void draw_swkbd(float h) {
    if (!g_swkbd_active.load()) return;
    std::unique_lock lk(g_swkbd_mu);
    if (!g_swkbd_active.load()) return;
    g_swkbd.last_frame_ns = plat::monotonic_ns();
    const ImGuiIO& io = ImGui::GetIO();
    const float sc = std::clamp(h / 720.0f, 0.75f, 4.0f);
    const bool pt = (menu_language() == 13);

    static uint64_t prev_swkbd_pad = 0;
    const uint64_t pad_now = g_pad_buttons.load();
    const bool appearing = g_swkbd.focus_input;
    g_swkbd.focus_input = false;
    const bool show_vkbd = plat::last_input_was_gamepad();
    const bool mode_changed = appearing || (show_vkbd != g_swkbd.last_vkbd_mode);
    g_swkbd.last_vkbd_mode = show_vkbd;
    if (appearing) {
        prev_swkbd_pad = pad_now;
        ImGui::SetNextWindowFocus();
    }
    const uint64_t pad_pressed = pad_now & ~prev_swkbd_pad;
    prev_swkbd_pad = pad_now;

    auto count_cp = [&]() -> size_t {
        size_t cp = 0;
        for (size_t i = 0; g_swkbd.buf[i]; ++i) {
            if ((static_cast<unsigned char>(g_swkbd.buf[i]) & 0xC0) != 0x80) ++cp;
        }
        return cp;
    };
    auto append_codepoint = [&](uint32_t codepoint) {
        if (codepoint < 32 || count_cp() >= g_swkbd.max_chars) return;
        char utf8[5]{};
        size_t n = 0;
        if (codepoint < 0x80) {
            utf8[0] = static_cast<char>(codepoint);
            n = 1;
        } else if (codepoint < 0x800) {
            utf8[0] = static_cast<char>(0xC0 | (codepoint >> 6));
            utf8[1] = static_cast<char>(0x80 | (codepoint & 0x3F));
            n = 2;
        } else if (codepoint < 0x10000) {
            utf8[0] = static_cast<char>(0xE0 | (codepoint >> 12));
            utf8[1] = static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
            utf8[2] = static_cast<char>(0x80 | (codepoint & 0x3F));
            n = 3;
        } else {
            utf8[0] = static_cast<char>(0xF0 | (codepoint >> 18));
            utf8[1] = static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F));
            utf8[2] = static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
            utf8[3] = static_cast<char>(0x80 | (codepoint & 0x3F));
            n = 4;
        }
        const size_t cur_len = std::strlen(g_swkbd.buf);
        const size_t cap = std::min(sizeof(g_swkbd.buf), g_swkbd.max_chars * 4 + 1);
        if (cur_len + n < cap) {
            std::memcpy(g_swkbd.buf + cur_len, utf8, n);
            g_swkbd.buf[cur_len + n] = '\0';
        }
    };
    auto pop_utf8 = [&]() {
        size_t len = std::strlen(g_swkbd.buf);
        while (len > 0) {
            --len;
            const unsigned char c = static_cast<unsigned char>(g_swkbd.buf[len]);
            g_swkbd.buf[len] = '\0';
            if ((c & 0xC0) != 0x80) break;
        }
    };

    ImGui::GetBackgroundDrawList()->AddRectFilled({0, 0}, io.DisplaySize, IM_COL32(4, 2, 10, 170));
    ImGui::SetNextWindowPos({io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f}, ImGuiCond_Always, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({std::min((show_vkbd ? 640.0f : 520.0f) * sc, io.DisplaySize.x * 0.92f), 0.0f}, ImGuiCond_Always);
    ImGuiWindowFlags wf = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                          ImGuiWindowFlags_NoSavedSettings;
    bool finish = false;
    bool ok = false;
    if (ImGui::Begin(g_swkbd.title.c_str(), nullptr, wf)) {
        ImGui::Spacing();
        ImGui::SetNextItemWidth(-1.0f);
        if (mode_changed && !show_vkbd) {
            ImGui::SetKeyboardFocusHere();
        }
        const size_t cap = std::min(sizeof(g_swkbd.buf), g_swkbd.max_chars * 4 + 1);
        if (ImGui::InputText("##swkbd_input", g_swkbd.buf, cap, ImGuiInputTextFlags_EnterReturnsTrue)) {
            finish = true;
            ok = true;
        }
        const bool input_active = ImGui::IsItemActive();
        if (show_vkbd && !input_active) {
            for (int i = 0; i < io.InputQueueCharacters.Size; ++i) {
                const uint32_t ch = io.InputQueueCharacters[i];
                if (ch >= 32) append_codepoint(ch);
            }
            if (ImGui::IsKeyPressed(ImGuiKey_Backspace)) pop_utf8();
        }
        // Enforce character limit (UTF-8 codepoints)
        size_t cp = 0, byte_pos = 0;
        while (g_swkbd.buf[byte_pos]) {
            if ((static_cast<unsigned char>(g_swkbd.buf[byte_pos]) & 0xC0) != 0x80) {
                if (cp >= g_swkbd.max_chars) {
                    g_swkbd.buf[byte_pos] = '\0';
                    break;
                }
                ++cp;
            }
            ++byte_pos;
        }
        ImGui::TextDisabled("%zu / %zu", cp, g_swkbd.max_chars);
        ImGui::Spacing();

        if (show_vkbd) {
            // Virtual QWERTY keyboard grid navigable with D-Pad / Left Stick + A
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float key_w = std::max(28.0f * sc, (avail_w - gap * 9.0f) / 10.0f);
            const float key_h = 36.0f * sc;

            static constexpr const char* kRow0[10] = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"};
            static constexpr const char* kRow1[10] = {"q", "w", "e", "r", "t", "y", "u", "i", "o", "p"};
            static constexpr const char* kRow1S[10] = {"Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"};
            static constexpr const char* kRow2[10] = {"a", "s", "d", "f", "g", "h", "j", "k", "l", "-"};
            static constexpr const char* kRow2S[10] = {"A", "S", "D", "F", "G", "H", "J", "K", "L", "-"};
            static constexpr const char* kRow3[8] = {"z", "x", "c", "v", "b", "n", "m", "_"};
            static constexpr const char* kRow3S[8] = {"Z", "X", "C", "V", "B", "N", "M", "_"};

            auto draw_key_row = [&](const char* const* keys, int count, const char* focus_target) {
                for (int i = 0; i < count; ++i) {
                    if (i > 0) ImGui::SameLine();
                    if (ImGui::Button(keys[i], {key_w, key_h})) {
                        append_codepoint(static_cast<unsigned char>(keys[i][0]));
                    }
                    if (mode_changed && focus_target && std::strcmp(keys[i], focus_target) == 0) {
                        ImGui::SetItemDefaultFocus();
                        ImGui::SetKeyboardFocusHere(-1);
                    }
                }
            };

            draw_key_row(kRow0, 10, nullptr);
            draw_key_row(g_swkbd.shift ? kRow1S : kRow1, 10, g_swkbd.shift ? "Q" : "q");
            draw_key_row(g_swkbd.shift ? kRow2S : kRow2, 10, nullptr);

            if (ImGui::Button(g_swkbd.shift ? "SHIFT*" : "Shift", {key_w, key_h})) {
                g_swkbd.shift = !g_swkbd.shift;
            }
            for (int i = 0; i < 8; ++i) {
                ImGui::SameLine();
                const char* lbl = g_swkbd.shift ? kRow3S[i] : kRow3[i];
                if (ImGui::Button(lbl, {key_w, key_h})) {
                    append_codepoint(static_cast<unsigned char>(lbl[0]));
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Bksp", {key_w, key_h})) {
                pop_utf8();
            }

            ImGui::Spacing();
            const float action_w = std::max(80.0f * sc, (avail_w - gap * 2.0f) / 3.0f);
            if (ImGui::Button(pt ? "Espaço" : "Space", {action_w, key_h})) {
                append_codepoint(' ');
            }
            ImGui::SameLine();
            if (ImGui::Button("OK", {action_w, key_h})) {
                finish = true;
                ok = true;
            }
            ImGui::SameLine();
            if (ImGui::Button(pt ? "Cancelar" : "Cancel", {action_w, key_h}) ||
                ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                finish = true;
                ok = false;
            }

            // Controller shortcuts (edge-triggered) while virtual keyboard is active.
            if (pad_pressed & plat::kX) pop_utf8();
            if (pad_pressed & plat::kY) append_codepoint(' ');
            if (pad_pressed & (plat::kL | plat::kZL)) g_swkbd.shift = !g_swkbd.shift;
            if (pad_pressed & plat::kPlus) {
                finish = true;
                ok = true;
            }
            if ((pad_pressed & plat::kB) && !input_active) {
                finish = true;
                ok = false;
            }

            ImGui::Spacing();
            ImGui::TextDisabled("%s", pt
                ? "Controle: D-Pad/Analógico mover  |  A: Tecla  |  X: Apagar  |  Y: Espaço  |  L: Shift  |  +: OK  |  B: Cancelar"
                : "Controller: D-Pad/Stick move  |  A: Key  |  X: Bksp  |  Y: Space  |  L: Shift  |  +: OK  |  B: Cancel");
        } else {
            const float btn_w = 120.0f * sc;
            if (ImGui::Button("OK", {btn_w, 0})) {
                finish = true;
                ok = true;
            }
            ImGui::SameLine();
            if (ImGui::Button(pt ? "Cancelar" : "Cancel", {btn_w, 0}) ||
                ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                finish = true;
                ok = false;
            }
        }
        ImGui::Spacing();
    }
    ImGui::End();
    if (finish) {
        g_swkbd.confirmed = ok;
        g_swkbd.done = true;
        g_swkbd_active.store(false);
        lk.unlock();
        g_swkbd_cv.notify_all();
    }
}

bool show_swkbd(const std::string& title, const std::string& initial_utf8, size_t max_chars, std::string& out_utf8) {
    if (!enabled() || plat::headless()) return false;
    std::unique_lock lk(g_swkbd_mu);
    g_swkbd.done = false;
    g_swkbd.confirmed = false;
    g_swkbd.focus_input = true;
    g_swkbd.shift = false;
    g_swkbd.last_vkbd_mode = plat::last_input_was_gamepad();
    g_swkbd.title = title.empty() ? "Enter Text" : title;
    g_swkbd.max_chars = std::clamp<size_t>(max_chars ? max_chars : 32, 1, 127);
    std::memset(g_swkbd.buf, 0, sizeof(g_swkbd.buf));
    const size_t copy_len = std::min(initial_utf8.size(), sizeof(g_swkbd.buf) - 1);
    std::memcpy(g_swkbd.buf, initial_utf8.data(), copy_len);
    g_swkbd.last_frame_ns = plat::monotonic_ns();
    g_swkbd_active.store(true);
    while (!g_swkbd.done) {
        g_swkbd_cv.wait_for(lk, std::chrono::milliseconds(16));
        if (g_swkbd.done) break;
        const uint64_t now = plat::monotonic_ns();
        if (now - g_swkbd.last_frame_ns > 50'000'000ull) {
            lk.unlock();
            nvn::present_ui_frame();
            lk.lock();
        }
    }
    const bool ok = g_swkbd.confirmed;
    if (ok) out_utf8 = g_swkbd.buf;
    return ok;
}

void draw_user_selector(float h) {
    if (!g_user_select_active.load()) return;
    std::unique_lock lk(g_user_select_mu);
    if (!g_user_select_active.load()) return;
    g_user_select.last_frame_ns = plat::monotonic_ns();
    const ImGuiIO& io = ImGui::GetIO();
    const float sc = std::clamp(h / 720.0f, 0.75f, 4.0f);
    const bool pt = (menu_language() == 13);

    static uint64_t prev_pad = 0;
    const uint64_t pad_now = g_pad_buttons.load();
    const bool appearing = g_user_select.focus_window;
    g_user_select.focus_window = false;
    if (appearing) {
        prev_pad = pad_now;
        ImGui::SetNextWindowFocus();
    }
    const uint64_t pad_pressed = pad_now & ~prev_pad;
    prev_pad = pad_now;

    ImGui::GetBackgroundDrawList()->AddRectFilled({0, 0}, io.DisplaySize, IM_COL32(4, 2, 10, 175));
    ImGui::SetNextWindowPos({io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f}, ImGuiCond_Always, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({std::min(460.0f * sc, io.DisplaySize.x * 0.90f), 0.0f}, ImGuiCond_Always);
    const ImGuiWindowFlags wf = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                ImGuiWindowFlags_NoSavedSettings;
    bool finish = false;
    UserSelectAction action = UserSelectAction::Cancel;
    uint64_t picked_lo = 0, picked_hi = 0;

    const char* title = pt ? "Selecionar Perfil###user_select" : "Select Profile###user_select";
    if (ImGui::Begin(title, nullptr, wf)) {
        ImGui::Spacing();
        bool any_selectable = false;
        for (const auto& u : g_user_select.users) {
            if (!u.disabled) {
                any_selectable = true;
                break;
            }
        }
        if (!any_selectable) {
            ImGui::TextWrapped("%s", pt
                ? "Nenhum outro perfil disponível. Continue como Convidado ou crie um novo perfil."
                : "No other local profiles available. Continue as Guest or create a new profile.");
            ImGui::Spacing();
        }

        const float btn_h = 38.0f * sc;
        bool focused_first = false;
        for (size_t i = 0; i < g_user_select.users.size(); ++i) {
            const auto& u = g_user_select.users[i];
            ImGui::PushID(int(i));
            if (u.disabled) {
                ImGui::BeginDisabled();
                std::string lbl = u.name + (pt ? "  (Em uso)" : "  (In use)");
                ImGui::Button(lbl.c_str(), {-1.0f, btn_h});
                ImGui::EndDisabled();
            } else {
                if (ImGui::Button(u.name.c_str(), {-1.0f, btn_h})) {
                    finish = true;
                    action = UserSelectAction::Selected;
                    picked_lo = u.lo;
                    picked_hi = u.hi;
                }
                if (appearing && !focused_first) {
                    focused_first = true;
                    ImGui::SetItemDefaultFocus();
                    ImGui::SetKeyboardFocusHere(-1);
                }
            }
            ImGui::PopID();
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        if (g_user_select.allow_create) {
            if (ImGui::Button(pt ? "+ Criar Novo Perfil" : "+ Create New Profile", {-1.0f, btn_h})) {
                finish = true;
                action = UserSelectAction::CreateNew;
            }
        }

        if (ImGui::Button(pt ? "Continuar como Convidado" : "Continue as Guest", {-1.0f, btn_h})) {
            finish = true;
            action = UserSelectAction::Cancel;
        }
        if (appearing && !focused_first) {
            ImGui::SetItemDefaultFocus();
            ImGui::SetKeyboardFocusHere(-1);
        }

        if (ImGui::IsKeyPressed(ImGuiKey_Escape) || (pad_pressed & plat::kB)) {
            finish = true;
            action = UserSelectAction::Cancel;
        }

        ImGui::Spacing();
        ImGui::TextDisabled("%s", pt
            ? "A / Clique: Selecionar  |  B / Esc: Continuar como Convidado"
            : "A / Click: Select  |  B / Esc: Continue as Guest");
        ImGui::Spacing();
    }
    ImGui::End();

    if (finish) {
        g_drain_buttons.store(pad_now & (plat::kA | plat::kB), std::memory_order_relaxed);
        g_user_select.action = action;
        g_user_select.selected_lo = picked_lo;
        g_user_select.selected_hi = picked_hi;
        g_user_select.done = true;
        g_user_select_active.store(false);
        lk.unlock();
        g_user_select_cv.notify_all();
    }
}

UserSelectAction show_user_selector(const std::vector<UserSelectEntry>& users, bool allow_create,
                                    uint64_t& out_lo, uint64_t& out_hi) {
    if (!enabled() || plat::headless()) return UserSelectAction::Cancel;
    std::unique_lock lk(g_user_select_mu);
    g_user_select.done = false;
    g_user_select.focus_window = true;
    g_user_select.allow_create = allow_create;
    g_user_select.action = UserSelectAction::Cancel;
    g_user_select.users = users;
    g_user_select.selected_lo = 0;
    g_user_select.selected_hi = 0;
    g_user_select.last_frame_ns = plat::monotonic_ns();
    g_user_select_active.store(true);
    while (!g_user_select.done) {
        g_user_select_cv.wait_for(lk, std::chrono::milliseconds(16));
        if (g_user_select.done) break;
        const uint64_t now = plat::monotonic_ns();
        if (now - g_user_select.last_frame_ns > 50'000'000ull) {
            lk.unlock();
            nvn::present_ui_frame();
            lk.lock();
        }
    }
    const UserSelectAction act = g_user_select.action;
    if (act == UserSelectAction::Selected) {
        out_lo = g_user_select.selected_lo;
        out_hi = g_user_select.selected_hi;
    }
    return act;
}

void notify(const char* text) { ui::notify(text); }
void notify_screenshot(const uint8_t* rgba, int w, int h) { ui::notify_screenshot(rgba, w, h); }

void ensure_context() {
    if (ImGui::GetCurrentContext()) return;
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini next to the game
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    io.BackendPlatformName = "nx_overlay";
    io.ConfigNavMoveSetMousePos = false;
    ui::load_fonts();
}

ImDrawData* build_frame(uint32_t w, uint32_t h) {
    ImGuiIO& io = ImGui::GetIO();
    static uint64_t last_ns = 0;
    uint64_t now = plat::monotonic_ns();
    io.DeltaTime = last_ns && now > last_ns ? std::min(float(double(now - last_ns) / 1e9), 0.25f) : 1.0f / 60.0f;
    last_ns = now;
    io.DisplaySize = {float(w), float(h)};
    const float scale = std::clamp(float(h) / 720.0f, 0.75f, 4.0f);
    io.FontGlobalScale = ui::font_scale(float(h));
    ui::apply_style(float(h));

    std::vector<Event> events;
    {
        std::lock_guard lk(g_lock);
        events.swap(g_events);
        if (g_has_pending) g_settings = g_pending, g_has_pending = false;
    }
    const int pm = g_pending_online_mode.exchange(-1, std::memory_order_acq_rel);
    if (pm >= 0) g_settings.online_mode = pm;
    bool changed = false;
    for (const Event& e : events) {
        switch (e.kind) {
            case Event::KeyEv:
                if (g_capture >= 0 && e.down) {  // the next key becomes the binding; Esc cancels
                    if (e.key != KeyEscape) {
                        if (g_capture < int(kControlCount))
                            g_settings.keyboard_bindings[size_t(g_capture)] = e.raw;
                        else if (g_capture < int(kControlCount + kHotkeyCount))
                            g_settings.hotkey_bindings[size_t(g_capture) - kControlCount] = e.raw;
                        changed = true;
                    }
                    g_capture = -1;
                    break;
                }
                if (e.key == KeyEscape && e.down && g_pad_capture_action.load() >= 0) {
                    cancel_pad_capture();
                    break;
                }
                if (e.key == KeyEscape && e.down && g_open && g_capture < 0 &&
                    !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup)) {
                    set_open(false, "Esc");
                    break;
                }
                if (ImGuiKey k = imgui_key(e.key); k != ImGuiKey_None) io.AddKeyEvent(k, e.down);
                break;
            case Event::Move: io.AddMousePosEvent(e.x, e.y); break;
            case Event::Button: io.AddMouseButtonEvent(e.raw, e.down); break;
            case Event::Wheel: io.AddMouseWheelEvent(0, e.y); break;
            case Event::Text: io.AddInputCharacter(e.ch); break;
        }
    }
    if (changed) settings_changed(true);
    // B on a controller backs out: inside a dropdown or an edit ImGui handles it; at the top it closes the menu.
    static uint64_t previous_pad = 0;
    const uint64_t pad = g_pad_buttons.load();
    if (g_open && (pad & ~previous_pad & plat::kB) && !g_swkbd_active.load() && !g_user_select_active.load() &&
        !crash_recovery::has_pending_crash() && g_capture < 0 && g_pad_capture_action.load() < 0 &&
        !ImGui::IsAnyItemActive() && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup))
        set_open(false, "B");
    previous_pad = pad;
    feed_pad(io);
    if (g_input_frames > 0) g_input_frames--;

    ImGui::NewFrame();
    bool open = g_open;
    static bool was_open = false;
    const bool appearing = open && !was_open;
    was_open = open;
    // the menu fades in over about 0.15 s and out a little faster (drawn, without input, until it's gone)
    static float reveal = 0;
    if (appearing) reveal = std::max(reveal, 0.04f);
    reveal = ui::approach(reveal, open ? 1.0f : 0.0f, open ? 18.0f : 26.0f);
    g_fading = !open && reveal > 0.0f;
    const ScreenFn screen = g_screen.load();
    if (screen) screen(float(w), float(h));  // under the menu, which the screen can open (its Settings)
    if (progress_wanted()) draw_progress(float(h));
    if (g_settings.metrics_enabled && !progress_wanted() && !screen) draw_metrics(float(h));  // (no game frames to measure yet)
    if (speedrun_timer_wanted() && !progress_wanted() && !screen) draw_speedrun_timer(float(h));
    if (open || reveal > 0.0f) {
        const float a = ui::smoothstep(reveal);
        ImGui::GetBackgroundDrawList()->AddRectFilled({0, 0}, io.DisplaySize, IM_COL32(4, 2, 10, int(120 * a)));
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, a);
        bool still_open = open;
        MenuContext c{g_settings, g_host, g_capture, open ? g_tab_request.exchange(-1) : -1, still_open, scale,
                      appearing, float(h), reveal};
        draw_menu(c);
        ImGui::PopStyleVar();
        if (open && c.tab_request >= 0 && c.tab_request != g_tab) log("overlay: tab %d", c.tab_request);
        if (open && c.tab_request >= 0) g_tab = c.tab_request;
        if (open && !still_open) set_open(false, "menu"), g_capture = -1;
    }
    if (g_swkbd_active.load()) draw_swkbd(float(h));
    if (g_user_select_active.load()) draw_user_selector(float(h));
    if (crash_recovery::has_pending_crash()) draw_crash_modal(float(h));
    ui::draw_notices(float(h));
    ImGui::Render();
    return ImGui::GetDrawData();
}

}  // namespace nx::overlay
