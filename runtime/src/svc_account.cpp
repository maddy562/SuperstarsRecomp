// acc:u0 (accounts) and the storage objects am hands out (launch parameters).
#include "ipc.h"
#include "kernel.h"
#include "platform.h"
#include "user_profiles.h"
#include "profile_image.h"
#include "hle_net.h"
#include "nextendo_client.h"
#include "overlay/overlay.h"

#include <nx/runtime.h>
#include <algorithm>
#include <fstream>
#include <filesystem>
#include <string_view>
static inline std::filesystem::path nx_u8path(std::string_view s) { return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size())); }

namespace nx {

// The launcher selects one local profile before the game starts.
const profiles::User& user() { return profiles::current(); }

// IStorage / IStorageAccessor over a byte blob (am's storage objects).
std::shared_ptr<Service> make_storage(std::vector<uint8_t> data) {
    auto blob = std::make_shared<std::vector<uint8_t>>(std::move(data));
    auto s = std::make_shared<Service>("IStorage");
    s->cmds[0] = [blob](IpcCtx& c) {  // Open -> IStorageAccessor
        auto a = std::make_shared<Service>("IStorageAccessor");
        a->cmds[0] = [blob](IpcCtx& c) { c.push<int64_t>(int64_t(blob->size())); return 0u; };  // GetSize
        a->cmds[11] = [blob](IpcCtx& c) {                                                       // Read(offset)
            int64_t off = c.arg<int64_t>(0);
            Buffer out = c.out_buf(0);
            if (off < 0 || uint64_t(off) > blob->size()) return 0x3E880u;  // out of bounds
            size_t n = std::min<size_t>(out.size, blob->size() - size_t(off));
            std::memcpy(reinterpret_cast<void*>(out.addr), blob->data() + off, n);
            return 0u;
        };
        c.push_object(a);
        return 0u;
    };
    return s;
}

std::shared_ptr<Service> preselected_user_storage() {
    std::vector<uint8_t> d(0x88, 0);
    uint32_t magic = 0xC79497CA, selected = 1;
    std::memcpy(d.data(), &magic, 4);
    std::memcpy(d.data() + 4, &selected, 4);
    std::memcpy(d.data() + 8, &user().lo, 8);
    std::memcpy(d.data() + 16, &user().hi, 8);
    return make_storage(std::move(d));
}

namespace {

std::vector<profiles::User> all_users() {
    const profiles::Database db = profiles::load(nx_u8path(plat::data_root()));
    std::vector<profiles::User> out = db.users;
    const auto& cur = user();
    const bool has_cur = std::any_of(out.begin(), out.end(), [&](const profiles::User& u) {
        return u.lo == cur.lo && u.hi == cur.hi;
    });
    if (!has_cur) out.insert(out.begin(), cur);
    return out;
}

profiles::User find_user(uint64_t lo, uint64_t hi) {
    for (const auto& u : all_users()) {
        if (u.lo == lo && u.hi == hi) return u;
    }
    return user();
}

void push_uid(IpcCtx& c, const profiles::User& u) {
    c.push<uint64_t>(u.lo);
    c.push<uint64_t>(u.hi);
}

void write_uid_list(IpcCtx& c, const std::vector<profiles::User>& users) {
    Buffer out = c.out_buf(0);
    if (out.addr && out.size >= 16) {
        std::memset(reinterpret_cast<void*>(out.addr), 0, out.size);
        const size_t cap = out.size / 16;
        const size_t n = std::min(users.size(), cap);
        for (size_t i = 0; i < n; ++i) {
            st<uint64_t>(out.addr + i * 16, users[i].lo);
            st<uint64_t>(out.addr + i * 16 + 8, users[i].hi);
        }
    }
}

std::shared_ptr<Service> profile(profiles::User u) {
    auto s = std::make_shared<Service>("IProfile");
    auto base = [u](IpcCtx& c) {  // ProfileBase {Uid; u64 last_edit; char nickname[0x20]}
        push_uid(c, u);
        c.push<uint64_t>(0);
        char name[0x20] = {};
        std::memcpy(name, u.name.data(), std::min(u.name.size(), sizeof(name) - 1));
        for (char ch : name) c.push<char>(ch);
    };
    s->cmds[0] = [base](IpcCtx& c) {  // Get(out UserData buffer) -> ProfileBase
        Buffer out = c.out_buf(0);
        if (out.addr) std::memset(reinterpret_cast<void*>(out.addr), 0, out.size);
        base(c);
        return 0u;
    };
    s->cmds[1] = [base](IpcCtx& c) { base(c); return 0u; };            // GetBase
    auto image = [u] {
        std::vector<uint8_t> bytes;
        if (u.icon.empty()) return bytes;
        if (u.icon.rfind("builtin:", 0) == 0 && u.icon.size() == 9)
            return profiles::builtin_icon(u.icon[8] - '0');
        std::ifstream f(nx_u8path(u.icon), std::ios::binary | std::ios::ate);
        if (!f) return bytes;
        const auto size = f.tellg();
        if (size <= 0 || size > 0x20000) return bytes;
        bytes.resize(size_t(size));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(bytes.data()), size) || !profiles::valid_icon(bytes)) bytes.clear();
        return bytes;
    };
    s->cmds[10] = [image](IpcCtx& c) { c.push<uint32_t>(uint32_t(image().size())); return 0u; };
    s->cmds[11] = [image](IpcCtx& c) {
        const auto bytes = image();
        const Buffer out = c.out_buf(0);
        const size_t n = out.addr ? std::min<size_t>(bytes.size(), out.size) : 0;
        if (n) std::memcpy(reinterpret_cast<void*>(out.addr), bytes.data(), n);
        c.push<uint32_t>(uint32_t(n));
        return 0u;
    };
    return s;
}

std::shared_ptr<Service> manager_for_application() {
    auto s = std::make_shared<Service>("IManagerForApplication");
    s->cmds[0] = [](IpcCtx& c) {  // CheckAvailability -> Result (0 when available)
        const bool avail = net::online_enabled() && nextendo::current_pid() != 0;
        log("acc: CheckAvailability -> %d (online=%d pid=%llu)", int(avail), int(net::online_enabled()),
            (unsigned long long)nextendo::current_pid());
        return avail ? 0u : ((124u << 9) | 200u);
    };
    s->cmds[1] = [](IpcCtx& c) {  // GetAccountId
        const uint64_t pid = nextendo::current_pid();
        log("acc: GetAccountId -> %llu", (unsigned long long)pid);
        c.push<uint64_t>(pid ? pid : 0x1234ABCD5678EF90ull);
        return 0u;
    };
    s->cmds[2] = [](IpcCtx& c) {  // EnsureIdTokenCacheAsync -> IAsyncContext
        log("acc: EnsureIdTokenCacheAsync");
        auto ev = std::make_shared<KEvent>();
        ev->state = std::make_shared<EventState>();
        ev->state->signaled = true;
        auto ctx = std::make_shared<Service>("IAsyncContext");
        ctx->cmds[0] = [ev](IpcCtx& ac) {  // GetSystemEvent
            ac.out_copy.push_back(handle_add(ev));
            return 0u;
        };
        ctx->cmds[1] = [](IpcCtx&) { return 0u; };                             // Cancel
        ctx->cmds[2] = [](IpcCtx& ac) { ac.push<uint8_t>(1); return 0u; };   // HasDone = true
        ctx->cmds[3] = [](IpcCtx&) {                                           // GetResult
            if (!net::online_enabled()) return (124u << 9) | 200u;
            const std::string tok = nextendo::get_baas_id_token("1.2.1");
            log("acc: AsyncContext::GetResult -> tok_len=%zu", tok.size());
            return tok.empty() ? ((124u << 9) | 200u) : 0u;
        };
        c.push_object(ctx);
        return 0u;
    };
    s->cmds[3] = [](IpcCtx& c) {  // LoadIdTokenCache(out buffer) -> u32 size
        const std::string jwt = nextendo::get_baas_id_token("1.2.1");
        Buffer out = c.out_buf(0);
        const uint32_t n = (out.addr && !jwt.empty()) ? uint32_t(std::min<size_t>(out.size, jwt.size())) : 0u;
        if (n) std::memcpy(reinterpret_cast<void*>(out.addr), jwt.data(), n);
        log("acc: LoadIdTokenCache -> %u bytes", n);
        c.push<uint32_t>(n);
        return jwt.empty() ? ((124u << 9) | 200u) : 0u;
    };
    return s;
}

void account(Service& s) {
    s.cmds[0] = [](IpcCtx& c) { c.push<int32_t>(int32_t(all_users().size())); return 0u; };  // GetUserCount
    s.cmds[1] = [](IpcCtx& c) {                                                               // GetUserExistence(uid)
        const uint64_t lo = c.arg<uint64_t>(0), hi = c.arg<uint64_t>(8);
        const auto users = all_users();
        const bool exists = std::any_of(users.begin(), users.end(), [&](const profiles::User& u) {
            return u.lo == lo && u.hi == hi;
        });
        c.push<uint8_t>(exists ? 1 : 0);
        return 0u;
    };
    s.cmds[2] = [](IpcCtx& c) { write_uid_list(c, all_users()); return 0u; };  // ListAllUsers
    s.cmds[3] = [](IpcCtx& c) { write_uid_list(c, {user()}); return 0u; };     // ListOpenUsers
    s.cmds[4] = [](IpcCtx& c) { push_uid(c, user()); return 0u; };             // GetLastOpenedUser
    s.cmds[5] = [](IpcCtx& c) {                                                // GetProfile(uid)
        const uint64_t lo = c.arg<uint64_t>(0), hi = c.arg<uint64_t>(8);
        c.push_object(profile(find_user(lo, hi)));
        return 0u;
    };
    s.cmds[50] = [](IpcCtx& c) { c.push<uint8_t>(0); return 0u; };             // IsUserRegistrationRequestPermitted
    s.cmds[51] = [](IpcCtx& c) { push_uid(c, user()); return 0u; };            // TrySelectUserWithoutInteraction
    s.cmds[100] = [](IpcCtx&) { return 0u; };                                  // InitializeApplicationInfo (old)
    s.cmds[101] = [](IpcCtx& c) { c.push_object(manager_for_application()); return 0u; };
    s.cmds[130] = [](IpcCtx& c) {                                              // ActivateOpenContextHolder
        c.push_object(std::make_shared<Service>("IOpenContext"));
        return 0u;
    };
    s.cmds[131] = [](IpcCtx& c) {                                              // ListOpenContextStoredUsers
        Buffer out = c.out_buf(0);
        if (out.addr && out.size) std::memset(reinterpret_cast<void*>(out.addr), 0, out.size);
        return 0u;
    };
    s.cmds[140] = [](IpcCtx&) { return 0u; };                                  // InitializeApplicationInfo
    s.cmds[141] = [](IpcCtx& c) { write_uid_list(c, all_users()); return 0u; };  // ListQualifiedUsers (SDK 16)
    s.cmds[160] = [](IpcCtx&) { return 0u; };                                  // InitializeApplicationInfoV2 (SDK 16)
    s.cmds[150] = [](IpcCtx& c) { c.push<uint8_t>(0); return 0u; };            // IsUserAccountSwitchLocked
}

constexpr uint32_t kAccountResultCancelledByUser = (1u << 9) | 124u;  // 0x27C

void hle_show_user_selector(CPU& c) {
    // nn::account::ShowUserSelector(Uid* outUid, const UserSelectionSettings& settings) -> Result
    const uint64_t out_uid = c.x[0];
    const uint64_t settings_ptr = c.x[1];
    std::vector<std::pair<uint64_t, uint64_t>> invalid_uids;
    if (settings_ptr) {
        for (int i = 0; i < 8; ++i) {
            const uint64_t lo = ld<uint64_t>(settings_ptr + uint64_t(i) * 16);
            const uint64_t hi = ld<uint64_t>(settings_ptr + uint64_t(i) * 16 + 8);
            if (lo || hi) invalid_uids.emplace_back(lo, hi);
        }
    }
    auto is_invalid = [&](uint64_t lo, uint64_t hi) {
        return std::any_of(invalid_uids.begin(), invalid_uids.end(), [&](const auto& p) {
            return p.first == lo && p.second == hi;
        });
    };

    for (;;) {
        const auto users = all_users();
        std::vector<overlay::UserSelectEntry> entries;
        entries.reserve(users.size());
        for (const auto& u : users) {
            entries.push_back({u.lo, u.hi, u.name, is_invalid(u.lo, u.hi)});
        }
        uint64_t picked_lo = 0, picked_hi = 0;
        const auto act = overlay::show_user_selector(entries, users.size() < 8, picked_lo, picked_hi);
        if (act == overlay::UserSelectAction::Selected && (picked_lo || picked_hi)) {
            if (out_uid) {
                st<uint64_t>(out_uid, picked_lo);
                st<uint64_t>(out_uid + 8, picked_hi);
            }
            log("acc: ShowUserSelector -> selected uid %016llx%016llx",
                (unsigned long long)picked_hi, (unsigned long long)picked_lo);
            c.x[0] = 0;
            return;
        }
        if (act == overlay::UserSelectAction::CreateNew) {
            std::string new_name;
            const std::string def_name = "Player " + std::to_string(users.size() + 1);
            if (overlay::show_swkbd("New Profile Name", def_name, 31, new_name)) {
                while (!new_name.empty() && new_name.front() == ' ') new_name.erase(new_name.begin());
                while (!new_name.empty() && new_name.back() == ' ') new_name.pop_back();
                if (!new_name.empty()) {
                    const auto root = nx_u8path(plat::data_root());
                    profiles::Database db = profiles::load(root);
                    if (db.valid && db.users.size() < 8) {
                        const profiles::User created = profiles::make_user(db, new_name);
                        db.users.push_back(created);
                        if (profiles::save(root, db)) {
                            if (out_uid) {
                                st<uint64_t>(out_uid, created.lo);
                                st<uint64_t>(out_uid + 8, created.hi);
                            }
                            log("acc: ShowUserSelector -> created & selected '%s' (%016llx%016llx)",
                                created.name.c_str(), (unsigned long long)created.hi, (unsigned long long)created.lo);
                            c.x[0] = 0;
                            return;
                        }
                    }
                }
            }
            continue;  // cancelled name input -> return to profile picker
        }
        log("acc: ShowUserSelector -> cancelled (Guest)");
        c.x[0] = kAccountResultCancelledByUser;
        return;
    }
}

ServiceRegistrar r_acc_u0("acc:u0", [] { auto s = std::make_shared<Service>("acc:u0"); account(*s); return s; });
ServiceRegistrar r_acc_u1("acc:u1", [] { auto s = std::make_shared<Service>("acc:u1"); account(*s); return s; });

}  // namespace

NX_HLE("_ZN2nn7account16ShowUserSelectorEPNS0_3UidERKNS0_21UserSelectionSettingsE", hle_show_user_selector);

}  // namespace nx
