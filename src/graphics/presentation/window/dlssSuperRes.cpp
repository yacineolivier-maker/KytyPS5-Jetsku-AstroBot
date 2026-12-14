// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0).
// SDK NGX : licence NVIDIA (hors du depot). Aucun code de vodka (GPL-3.0). Voir dlssSuperRes.h.

#include "graphics/presentation/window/dlssSuperRes.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/presentation/window/frameGenInputs.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

#if KYTY_HAVE_NGX
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_vk.h>
#endif

namespace Libs::Graphics::DlssSr {

namespace {

const char* Env(const char* name) {
	const char* v = std::getenv(name);
	return v != nullptr && v[0] != '\0' ? v : nullptr;
}

std::wstring ExeDir() {
	wchar_t path[MAX_PATH] {};
	GetModuleFileNameW(nullptr, path, MAX_PATH);
	std::wstring dir(path);
	return dir.substr(0, dir.find_last_of(L"\\/") + 1);
}

Mode ParseMode() {
	const char* v = Env("KYTY_DLSS_SR");
	if (v == nullptr || std::strcmp(v, "0") == 0 || _stricmp(v, "off") == 0) {
		return Mode::Off;
	}
	if (_stricmp(v, "releve") == 0 || _stricmp(v, "probe") == 0) {
		return Mode::Releve;
	}
	if (_stricmp(v, "dlaa") == 0) {
		return Mode::Dlaa;
	}
	if (_stricmp(v, "on") == 0 || std::strcmp(v, "1") == 0 || _stricmp(v, "uq") == 0) {
		return Mode::On;
	}
	return Mode::Off;
}

} // namespace

Mode GetMode() {
	static const Mode mode = [] {
		const Mode m = ParseMode();
		if (m != Mode::Off) {
			Log("KYTY_DLSS_SR=%s : mode %s", Env("KYTY_DLSS_SR"),
			    m == Mode::Releve ? "releve (aucun changement d'image)" : m == Mode::Dlaa ? "DLAA" : "on (taille CB0)");
		} else if (Env("KYTY_DLSS_SR") != nullptr) {
			std::printf("DLSS SR : valeur KYTY_DLSS_SR=%s inconnue, coupe\n", Env("KYTY_DLSS_SR"));
			std::fflush(stdout);
		}
		return m;
	}();
	return mode;
}

void Log(const char* fmt, ...) {
	char    buffer[2048];
	va_list args;
	va_start(args, fmt);
	std::vsnprintf(buffer, sizeof(buffer), fmt, args);
	va_end(args);

	static std::mutex mutex;
	static FILE*      file   = nullptr;
	static bool       opened = false;
	std::scoped_lock  lock(mutex);
	if (!opened) {
		opened                 = true;
		const std::wstring dir = ExeDir() + L"_DLSS";
		CreateDirectoryW(dir.c_str(), nullptr);
		file = _wfopen((dir + L"\\dlss-sr.log").c_str(), L"ab");
		if (file != nullptr) {
			SYSTEMTIME t {};
			GetLocalTime(&t);
			std::fprintf(file, "\r\n===== session du %02u/%02u/%04u %02u:%02u:%02u (pid %lu) =====\r\n", t.wDay, t.wMonth,
			             t.wYear, t.wHour, t.wMinute, t.wSecond, GetCurrentProcessId());
		}
	}
	if (file == nullptr) {
		return;
	}
	SYSTEMTIME t {};
	GetLocalTime(&t);
	std::fprintf(file, "[%02u:%02u:%02u.%03u] %s\r\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, buffer);
	std::fflush(file);
}

bool LogDue() {
	static std::atomic<int64_t> last {0};
	const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	int64_t prev = last.load(std::memory_order_relaxed);
	if (prev != 0 && now - prev < 1000) {
		return false;
	}
	return last.compare_exchange_strong(prev, now, std::memory_order_relaxed);
}

const char* FormatName(uint32_t vk_format, char (&buffer)[24]) {
	switch (vk_format) {
		case 37: return "R8G8B8A8_UNORM";
		case 43: return "R8G8B8A8_SRGB";
		case 44: return "B8G8R8A8_UNORM";
		case 64: return "A2B10G10R10_UNORM";
		case 76: return "R16_SFLOAT";
		case 83: return "R16G16_SFLOAT";
		case 78: return "R16G16_SNORM";
		case 77: return "R16G16_UNORM";
		case 91: return "R16G16B16A16_UNORM";
		case 97: return "R16G16B16A16_SFLOAT";
		case 100: return "R32_SFLOAT";
		case 98: return "R32_UINT";
		case 103: return "R32G32_SFLOAT";
		case 109: return "R32G32B32A32_SFLOAT";
		case 122: return "B10G11R11_UFLOAT";
		case 123: return "E5B9G9R9_UFLOAT";
		case 126: return "D32_SFLOAT";
		case 129: return "D24_UNORM_S8";
		case 130: return "D32_SFLOAT_S8";
		case 9: return "R8_UNORM";
		case 16: return "R8G8_UNORM";
		default: std::snprintf(buffer, sizeof(buffer), "fmt%u", vk_format); return buffer;
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Modes dlaa / on : DLSS SR par NGX (Vulkan) directement, sans Streamline.

namespace {

std::atomic<uint64_t> g_fallbacks {0};

#if KYTY_HAVE_NGX

int EnvInt(const char* name, int def) {
	const char* v = Env(name);
	return v != nullptr ? std::atoi(v) : def;
}

// Reglage d'entree : KYTY_DLSS_SR_<x>, a defaut KYTY_DLSSG_<x>.
const char* EnvInput(const char* sr_name, const char* dlssg_name) {
	const char* v = Env(sr_name);
	return v != nullptr ? v : Env(dlssg_name);
}

float EnvInputSign(const char* sr_name, const char* dlssg_name, float def) {
	const char* v = EnvInput(sr_name, dlssg_name);
	if (v == nullptr) {
		return def;
	}
	return std::strtof(v, nullptr) < 0.0f ? -1.0f : 1.0f;
}

bool EnvInputFlag(const char* sr_name, const char* dlssg_name, bool def) {
	const char* v = EnvInput(sr_name, dlssg_name);
	if (v == nullptr) {
		return def;
	}
	return std::strcmp(v, "0") != 0;
}

bool IsDepth32(VkFormat f) {
	return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool IsFloatColor(VkFormat f) {
	switch (f) {
		case VK_FORMAT_R16G16B16A16_SFLOAT:
		case VK_FORMAT_R32G32B32A32_SFLOAT:
		case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
		case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
		case VK_FORMAT_R16G16B16_SFLOAT:
		case VK_FORMAT_R32G32B32_SFLOAT: return true;
		default: return false;
	}
}

// GUID propre au portage (le meme que DLSS-G, dlssgFrameGen.cpp : NGX exige projectId + engineVersion).
constexpr const char* kProjectId     = "a3f6c2d1-58b4-4e07-9d2a-7c1e5b90f4a6";
constexpr const char* kEngineVersion = "1.0";
// Liberation differee (images, fonction NGX) : le GPU peut encore lire les anciennes pendant quelques images.
constexpr uint64_t kGraveDelay = 16;

struct Grave {
	FrameGenInputs::Image image;
	NVSDK_NGX_Handle*     feature    = nullptr;
	uint64_t              release_at = 0;
};

struct FeatureKey {
	uint32_t width = 0, height = 0, out_width = 0, out_height = 0;
	int      quality = 0, flags = 0;
	uint32_t preset  = 0;
	bool     operator==(const FeatureKey&) const = default;
};

struct NgxState {
	std::mutex mutex;
	bool       init_tried = false;
	bool       ready      = false; // NGX initialise, DLSS SR disponible
	bool       dead       = false; // echec definitif : repli permanent

	NVSDK_NGX_Parameter* params  = nullptr;
	NVSDK_NGX_Handle*    feature = nullptr;
	FeatureKey           key;
	uint32_t             preset_used = 0;

	FrameGenInputs::Image color, motion, depth, output;
	VkBuffer              staging      = VK_NULL_HANDLE;
	VkDeviceMemory        staging_mem  = VK_NULL_HANDLE;
	VkDeviceSize          staging_size = 0;
	std::vector<Grave>    graves;

	uint64_t evaluations = 0;
	uint64_t logged_evaluations = 0;
	int64_t  last_eval_ms = 0;
	int64_t  last_log_ms  = 0;
	bool     reset_next   = true;

	// Reglages lus une fois.
	float    jitter_sign    = 1.0f;
	float    mvec_sign      = -1.0f;
	bool     depth_inverted = false;
	bool     mvec_jittered  = true;
	bool     auto_exposure  = true;
	uint32_t preset         = 11; // K
};

NgxState& N() {
	static NgxState n;
	return n;
}

int64_t NowMs() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

const char* ResultText(NVSDK_NGX_Result r, char (&buffer)[32]) {
	std::snprintf(buffer, sizeof(buffer), "0x%08x", static_cast<unsigned>(r));
	return buffer;
}

void NgxLogCallback(const char* message, NVSDK_NGX_Logging_Level /*level*/, NVSDK_NGX_Feature /*source*/) {
	static std::atomic<int> lines {0};
	if (lines.fetch_add(1) < 2000 && message != nullptr) {
		std::string m(message);
		while (!m.empty() && (m.back() == '\n' || m.back() == '\r')) {
			m.pop_back();
		}
		Log("NGX : %s", m.c_str());
	}
}

std::wstring Widen(const char* s) {
	const int    n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
	std::wstring out(n > 0 ? n - 1 : 0, L'\0');
	if (n > 0) {
		MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), n);
	}
	return out;
}

std::wstring ModelDir() {
	if (const char* v = Env("KYTY_DLSS_SR_DIR")) {
		return Widen(v);
	}
	const std::wstring runtime = Env("KYTY_DLSSG_DIR") != nullptr ? Widen(Env("KYTY_DLSSG_DIR")) : ExeDir() + L"dlssg";
	return runtime + L"\\dlss";
}

std::string Narrow(const std::wstring& s) {
	const int   n = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, nullptr, 0, nullptr, nullptr);
	std::string out(n > 0 ? n - 1 : 0, '\0');
	if (n > 0) {
		WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, out.data(), n, nullptr, nullptr);
	}
	return out;
}

// Une fois, sur le fil de rendu, apres la creation du peripherique.
bool InitNgx(GraphicContext& g) {
	auto& n = N();
	if (n.init_tried) {
		return n.ready;
	}
	n.init_tried     = true;
	n.jitter_sign    = EnvInputSign("KYTY_DLSS_SR_JITTER_SIGN", "KYTY_DLSSG_JITTER_SIGN", 1.0f);
	n.mvec_sign      = EnvInputSign("KYTY_DLSS_SR_MVEC_SIGN", "KYTY_DLSSG_MVEC_SIGN", -1.0f);
	n.depth_inverted = EnvInputFlag("KYTY_DLSS_SR_DEPTH_INVERTED", "KYTY_DLSSG_DEPTH_INVERTED", false);
	n.mvec_jittered  = EnvInputFlag("KYTY_DLSS_SR_MVEC_JITTERED", "KYTY_DLSSG_MVEC_JITTERED", true);
	n.auto_exposure  = EnvInt("KYTY_DLSS_SR_AUTOEXPOSURE", 1) != 0;
	if (const char* p = Env("KYTY_DLSS_SR_PRESET"); p != nullptr) {
		const char c = static_cast<char>(p[0] >= 'a' && p[0] <= 'z' ? p[0] - 'a' + 'A' : p[0]);
		if (c >= 'A' && c <= 'O') {
			n.preset = static_cast<uint32_t>(c - 'A' + 1);
		} else if (c == '0') {
			n.preset = 0; // defaut de NGX
		}
	}
	Log("reglages : jitter x%+.0f, vecteurs x%+.0f (UV -> pixels), profondeur %s, vecteurs %s jitter, exposition %s, "
	    "preregle %c, nettete 0",
	    n.jitter_sign, n.mvec_sign, n.depth_inverted ? "inversee" : "non inversee", n.mvec_jittered ? "avec" : "sans",
	    n.auto_exposure ? "automatique" : "fixe 1,0", n.preset == 0 ? '0' : static_cast<char>('A' + n.preset - 1));

	const std::wstring model_dir = ModelDir();
	const std::wstring data_dir  = ExeDir() + L"_DLSS";
	CreateDirectoryW(data_dir.c_str(), nullptr);
	if (GetFileAttributesW((model_dir + L"\\nvngx_dlss.dll").c_str()) == INVALID_FILE_ATTRIBUTES) {
		Log("ATTENTION : %s\\nvngx_dlss.dll absent (NGX cherchera aussi a cote de l'executable et dans le pilote)",
		    Narrow(model_dir).c_str());
	}
	static std::wstring          path_storage;
	static const wchar_t*        paths[1];
	path_storage = model_dir;
	paths[0]     = path_storage.c_str();
	NVSDK_NGX_FeatureCommonInfo info {};
	info.PathListInfo.Path                 = paths;
	info.PathListInfo.Length               = 1;
	info.LoggingInfo.LoggingCallback       = NgxLogCallback;
	const char* ngx_log                    = Env("KYTY_DLSS_SR_NGX_LOG");
	info.LoggingInfo.MinimumLoggingLevel   = ngx_log != nullptr && _stricmp(ngx_log, "verbose") == 0
	                                             ? NVSDK_NGX_LOGGING_LEVEL_VERBOSE
	                                             : NVSDK_NGX_LOGGING_LEVEL_ON;
	info.LoggingInfo.DisableOtherLoggingSinks = false;

	const auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	char        rt[32];
	NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID(
	    kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kEngineVersion, data_dir.c_str(), static_cast<VkInstance>(g.instance),
	    static_cast<VkPhysicalDevice>(g.physical_device), static_cast<VkDevice>(g.device), d.vkGetInstanceProcAddr,
	    d.vkGetDeviceProcAddr, &info, NVSDK_NGX_Version_API);
	if (NVSDK_NGX_FAILED(r)) {
		Log("ECHEC NVSDK_NGX_VULKAN_Init_with_ProjectID -> %s (modeles cherches dans %s) : repli permanent sur le "
		    "dessin du jeu",
		    ResultText(r, rt), Narrow(model_dir).c_str());
		n.dead = true;
		return false;
	}
	NVSDK_NGX_Parameter* caps = nullptr;
	r                         = NVSDK_NGX_VULKAN_GetCapabilityParameters(&caps);
	if (NVSDK_NGX_FAILED(r) || caps == nullptr) {
		Log("ECHEC NVSDK_NGX_VULKAN_GetCapabilityParameters -> %s : repli permanent", ResultText(r, rt));
		n.dead = true;
		return false;
	}
	int available = 0, needs_driver = 0, init_result = 0;
	unsigned int min_major = 0, min_minor = 0;
	NVSDK_NGX_Parameter_GetI(caps, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
	NVSDK_NGX_Parameter_GetI(caps, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_driver);
	NVSDK_NGX_Parameter_GetUI(caps, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, &min_major);
	NVSDK_NGX_Parameter_GetUI(caps, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, &min_minor);
	NVSDK_NGX_Parameter_GetI(caps, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &init_result);
	Log("NGX initialise (modeles : %s) : DLSS SR disponible %d, pilote a mettre a jour %d (minimum %u.%u), "
	    "resultat d'initialisation 0x%08x",
	    Narrow(model_dir).c_str(), available, needs_driver, min_major, min_minor, static_cast<unsigned>(init_result));
	NVSDK_NGX_VULKAN_DestroyParameters(caps);
	if (available == 0) {
		Log("DLSS SR indisponible : repli permanent sur le dessin du jeu");
		n.dead = true;
		return false;
	}
	r = NVSDK_NGX_VULKAN_AllocateParameters(&n.params);
	if (NVSDK_NGX_FAILED(r) || n.params == nullptr) {
		Log("ECHEC NVSDK_NGX_VULKAN_AllocateParameters -> %s : repli permanent", ResultText(r, rt));
		n.dead = true;
		return false;
	}
	n.ready = true;
	return true;
}

void Bury(FrameGenInputs::Image& image) {
	auto& n = N();
	if (image.image != VK_NULL_HANDLE) {
		n.graves.push_back({image, nullptr, n.evaluations + kGraveDelay});
	}
	image = {};
}

void ReleaseGraves(GraphicContext& g, bool all) {
	auto&          n      = N();
	const VkDevice device = static_cast<VkDevice>(g.device);
	for (size_t i = 0; i < n.graves.size();) {
		auto& grave = n.graves[i];
		if (!all && grave.release_at > n.evaluations) {
			i++;
			continue;
		}
		FrameGenInputs::DestroyImage(device, grave.image);
		if (grave.feature != nullptr) {
			NVSDK_NGX_VULKAN_ReleaseFeature(grave.feature);
		}
		n.graves.erase(n.graves.begin() + static_cast<std::ptrdiff_t>(i));
	}
}

// Image a nous (copie d'entree ou sortie) au format et a la taille voulus ; l'ancienne est liberee plus tard.
bool EnsureImage(GraphicContext& g, FrameGenInputs::Image& image, VkFormat format, uint32_t w, uint32_t h,
                 VkImageUsageFlags extra, const char* what) {
	if (image.image != VK_NULL_HANDLE && image.info.format == format && image.info.extent.width == w &&
	    image.info.extent.height == h) {
		return true;
	}
	Bury(image);
	if (!FrameGenInputs::CreateImage(g, image, format, {w, h}, extra, true)) {
		char f[24];
		Log("ECHEC creation de l'image %s (%s, %ux%u)", what, FormatName(static_cast<uint32_t>(format), f), w, h);
		FrameGenInputs::DestroyImage(static_cast<VkDevice>(g.device), image);
		return false;
	}
	return true;
}

bool EnsureStaging(GraphicContext& g, VkDeviceSize size) {
	auto& n = N();
	if (n.staging != VK_NULL_HANDLE && n.staging_size >= size) {
		return true;
	}
	const auto&    d      = VULKAN_HPP_DEFAULT_DISPATCHER;
	const VkDevice device = static_cast<VkDevice>(g.device);
	if (n.staging != VK_NULL_HANDLE) {
		// Rare (agrandissement du rendu) : le tampon peut encore servir a une image en vol ; on le garde (fuite
		// bornee) plutot que d'attendre le GPU.
		n.staging     = VK_NULL_HANDLE;
		n.staging_mem = VK_NULL_HANDLE;
	}
	VkBufferCreateInfo info {};
	info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size        = size;
	info.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (d.vkCreateBuffer(device, &info, nullptr, &n.staging) != VK_SUCCESS) {
		n.staging = VK_NULL_HANDLE;
		return false;
	}
	VkMemoryRequirements req {};
	d.vkGetBufferMemoryRequirements(device, n.staging, &req);
	VkMemoryAllocateInfo alloc {};
	alloc.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize  = req.size;
	alloc.memoryTypeIndex = FrameGenInputs::FindMemoryType(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (alloc.memoryTypeIndex == UINT32_MAX ||
	    d.vkAllocateMemory(device, &alloc, nullptr, &n.staging_mem) != VK_SUCCESS ||
	    d.vkBindBufferMemory(device, n.staging, n.staging_mem, 0) != VK_SUCCESS) {
		return false;
	}
	n.staging_size = size;
	return true;
}

// Barriere d'image large (ALL_COMMANDS des deux cotes) : une fois par image, ordonne avec tout ce qui precede/suit.
void Barrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, uint32_t mip, uint32_t layer,
             VkImageLayout from, VkImageLayout to, VkAccessFlags src_access, VkAccessFlags dst_access) {
	VkImageMemoryBarrier b {};
	b.sType                         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask                 = src_access;
	b.dstAccessMask                 = dst_access;
	b.oldLayout                     = from;
	b.newLayout                     = to;
	b.srcQueueFamilyIndex           = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex           = VK_QUEUE_FAMILY_IGNORED;
	b.image                         = image;
	b.subresourceRange.aspectMask   = aspect;
	b.subresourceRange.baseMipLevel = mip;
	b.subresourceRange.levelCount   = 1;
	b.subresourceRange.baseArrayLayer = layer;
	b.subresourceRange.layerCount   = 1;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
	                                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
	                                                   1, &b);
}

void BufferBarrier(VkCommandBuffer cmd, VkBuffer buffer, VkAccessFlags src_access, VkAccessFlags dst_access) {
	VkBufferMemoryBarrier b {};
	b.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
	b.srcAccessMask       = src_access;
	b.dstAccessMask       = dst_access;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.buffer              = buffer;
	b.size                = VK_WHOLE_SIZE;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
	                                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 1, &b, 0,
	                                                   nullptr);
}

// Copie couleur -> couleur d'un rectangle w x h (origine 0,0) ; la source du jeu est en lecture (ro) avant/apres.
void CopyGameToOwn(VkCommandBuffer cmd, const GameImage& src, const FrameGenInputs::Image& dst, uint32_t w,
                   uint32_t h) {
	constexpr auto ro = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	Barrier(cmd, src.image, VK_IMAGE_ASPECT_COLOR_BIT, src.mip, src.layer, ro, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	Barrier(cmd, dst.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, VK_IMAGE_LAYOUT_UNDEFINED,
	        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
	VkImageCopy region {};
	region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src.mip, src.layer, 1};
	region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.extent         = {w, h, 1};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdCopyImage(cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
	                                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	Barrier(cmd, src.image, VK_IMAGE_ASPECT_COLOR_BIT, src.mip, src.layer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ro,
	        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
	Barrier(cmd, dst.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ro,
	        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}

// Profondeur D32 / D32S8 du jeu -> tampon -> R32F a nous (meme methode que frameGenInputs).
void CopyDepth(VkCommandBuffer cmd, const GameImage& depth, const FrameGenInputs::Image& dst, VkBuffer staging,
               uint32_t w, uint32_t h) {
	const auto&    d      = VULKAN_HPP_DEFAULT_DISPATCHER;
	constexpr auto ro     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	const auto     aspect = depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT
	                            ? VkImageAspectFlags {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT}
	                            : VkImageAspectFlags {VK_IMAGE_ASPECT_DEPTH_BIT};
	VkBufferImageCopy to_buffer {};
	to_buffer.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, depth.mip, depth.layer, 1};
	to_buffer.imageExtent      = {w, h, 1};
	BufferBarrier(cmd, staging, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	Barrier(cmd, depth.image, aspect, depth.mip, depth.layer, ro, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	d.vkCmdCopyImageToBuffer(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, &to_buffer);
	Barrier(cmd, depth.image, aspect, depth.mip, depth.layer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ro,
	        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
	BufferBarrier(cmd, staging, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	Barrier(cmd, dst.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, VK_IMAGE_LAYOUT_UNDEFINED,
	        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
	VkBufferImageCopy to_image = to_buffer;
	to_image.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	d.vkCmdCopyBufferToImage(cmd, staging, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &to_image);
	Barrier(cmd, dst.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ro,
	        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}

// Resultat (a nous, TRANSFER_SRC) -> cible du jeu (TRANSFER_DST a l'appel, laissee ainsi).
void CopyOwnToGame(VkCommandBuffer cmd, const FrameGenInputs::Image& src, const GameImage& dst) {
	VkImageCopy region {};
	region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst.mip, dst.layer, 1};
	region.extent         = {dst.width, dst.height, 1};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdCopyImage(cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
	                                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

NVSDK_NGX_Resource_VK Resource(const FrameGenInputs::Image& image, bool read_write) {
	VkImageSubresourceRange range {};
	range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	range.levelCount = 1;
	range.layerCount = 1;
	return NVSDK_NGX_Create_ImageView_Resource_VK(image.view, image.image, range, image.info.format,
	                                              image.info.extent.width, image.info.extent.height, read_write);
}

NVSDK_NGX_PerfQuality_Value QualityFor(Mode mode, uint32_t w, uint32_t out_w) {
	if (mode == Mode::Dlaa) {
		return NVSDK_NGX_PerfQuality_Value_DLAA;
	}
	const float r = out_w != 0 ? static_cast<float>(w) / static_cast<float>(out_w) : 1.0f;
	if (r >= 0.99f) return NVSDK_NGX_PerfQuality_Value_DLAA;
	if (r >= 0.74f) return NVSDK_NGX_PerfQuality_Value_UltraQuality;
	if (r >= 0.64f) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
	if (r >= 0.56f) return NVSDK_NGX_PerfQuality_Value_Balanced;
	if (r >= 0.48f) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
	return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
}

const char* QualityName(int q) {
	switch (q) {
		case NVSDK_NGX_PerfQuality_Value_DLAA: return "DLAA";
		case NVSDK_NGX_PerfQuality_Value_UltraQuality: return "Ultra qualite";
		case NVSDK_NGX_PerfQuality_Value_MaxQuality: return "Qualite";
		case NVSDK_NGX_PerfQuality_Value_Balanced: return "Equilibre";
		case NVSDK_NGX_PerfQuality_Value_MaxPerf: return "Performance";
		default: return "Ultra performance";
	}
}

void SetPresetHints(NVSDK_NGX_Parameter* p, uint32_t preset) {
	NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, preset);
	NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality, preset);
	NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, preset);
	NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, preset);
	NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, preset);
	NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, preset);
}

// Fonction DLSS pour cette cle (creee dans `cmd`) ; l'ancienne est liberee plus tard.
bool EnsureFeature(GraphicContext& g, VkCommandBuffer cmd, const FeatureKey& key) {
	auto& n = N();
	if (n.feature != nullptr && n.key == key) {
		return true;
	}
	if (n.feature != nullptr) {
		n.graves.push_back({{}, n.feature, n.evaluations + kGraveDelay});
		n.feature = nullptr;
	}
	NVSDK_NGX_DLSS_Create_Params create {};
	create.Feature.InWidth            = key.width;
	create.Feature.InHeight           = key.height;
	create.Feature.InTargetWidth      = key.out_width;
	create.Feature.InTargetHeight     = key.out_height;
	create.Feature.InPerfQualityValue = static_cast<NVSDK_NGX_PerfQuality_Value>(key.quality);
	create.InFeatureCreateFlags       = key.flags;
	create.InEnableOutputSubrects     = false;
	char             rt[32];
	uint32_t         preset = key.preset;
	NVSDK_NGX_Result r      = NVSDK_NGX_Result_Fail;
	for (int attempt = 0; attempt < 2; attempt++) {
		SetPresetHints(n.params, preset);
		r = NGX_VULKAN_CREATE_DLSS_EXT1(static_cast<VkDevice>(g.device), cmd, 1, 1, &n.feature, n.params, &create);
		if (NVSDK_NGX_SUCCEED(r) && n.feature != nullptr) {
			break;
		}
		Log("ECHEC creation DLSS (preregle %c) -> %s", preset == 0 ? '0' : static_cast<char>('A' + preset - 1),
		    ResultText(r, rt));
		n.feature = nullptr;
		if (preset != 11) {
			break;
		}
		preset = 10; // J en repli de K
	}
	if (n.feature == nullptr) {
		return false;
	}
	n.key         = key;
	n.preset_used = preset;
	n.reset_next  = true;
	Log("fonction DLSS creee : rendu %ux%u -> sortie %ux%u, %s, preregle %c, drapeaux 0x%x (HDR %d, vecteurs basse "
	    "resolution %d, vecteurs avec jitter %d, profondeur inversee %d, exposition auto %d)",
	    key.width, key.height, key.out_width, key.out_height, QualityName(key.quality),
	    preset == 0 ? '0' : static_cast<char>('A' + preset - 1), key.flags,
	    (key.flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) != 0, (key.flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) != 0,
	    (key.flags & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) != 0,
	    (key.flags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0,
	    (key.flags & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) != 0);
	return true;
}

#endif // KYTY_HAVE_NGX

} // namespace

void AppendInstanceExtensions(std::vector<const char*>& required, const std::vector<vk::ExtensionProperties>& available) {
#if KYTY_HAVE_NGX
	const Mode mode = GetMode();
	if (mode != Mode::Dlaa && mode != Mode::On) {
		return;
	}
	unsigned int  instance_count = 0, device_count = 0;
	const char**  instance_exts = nullptr;
	const char**  device_exts   = nullptr;
	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_RequiredExtensions(&instance_count, &instance_exts, &device_count,
	                                                         &device_exts))) {
		Log("NVSDK_NGX_VULKAN_RequiredExtensions a echoue : aucune extension d'instance ajoutee");
		return;
	}
	for (unsigned int i = 0; i < instance_count; i++) {
		const char* e       = instance_exts[i];
		bool        present = false;
		for (const char* r: required) {
			present = present || std::strcmp(r, e) == 0;
		}
		bool offered = false;
		for (const auto& a: available) {
			offered = offered || std::strcmp(a.extensionName, e) == 0;
		}
		if (present) {
			continue;
		}
		if (offered) {
			required.push_back(e);
			Log("extension d'instance ajoutee pour NGX : %s", e);
		} else {
			Log("extension d'instance ABSENTE pour NGX : %s", e);
		}
	}
#else
	(void)required;
	(void)available;
#endif
}

void AppendDeviceExtensions(std::vector<const char*>& extensions, const std::vector<vk::ExtensionProperties>& available) {
#if KYTY_HAVE_NGX
	const Mode mode = GetMode();
	if (mode != Mode::Dlaa && mode != Mode::On) {
		return;
	}
	unsigned int  instance_count = 0, device_count = 0;
	const char**  instance_exts = nullptr;
	const char**  device_exts   = nullptr;
	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_RequiredExtensions(&instance_count, &instance_exts, &device_count,
	                                                         &device_exts))) {
		Log("NVSDK_NGX_VULKAN_RequiredExtensions a echoue : aucune extension de peripherique ajoutee");
		return;
	}
	for (unsigned int i = 0; i < device_count; i++) {
		const char* e       = device_exts[i];
		bool        present = false;
		for (const char* r: extensions) {
			present = present || std::strcmp(r, e) == 0;
		}
		bool offered = false;
		for (const auto& a: available) {
			offered = offered || std::strcmp(a.extensionName, e) == 0;
		}
		if (present) {
			Log("extension de peripherique pour NGX deja presente : %s", e);
			continue;
		}
		if (offered) {
			extensions.push_back(e);
			Log("extension de peripherique ajoutee pour NGX : %s", e);
		} else {
			Log("extension de peripherique ABSENTE pour NGX : %s", e);
		}
	}
#else
	(void)extensions;
	(void)available;
#endif
}

void NoteFallback(const char* why) {
	const uint64_t n = g_fallbacks.fetch_add(1) + 1;
	// Les 16 premiers, puis un sur 600 (~10 s a 60 passes/s).
	if (n <= 16 || n % 600 == 0) {
		Log("repli sur le dessin du jeu (%llu) : %s", static_cast<unsigned long long>(n), why);
	}
}

const char* Refuse(const Inputs& in) {
#if KYTY_HAVE_NGX
	const Mode mode = GetMode();
	if (mode != Mode::Dlaa && mode != Mode::On) {
		return "mode sans DLSS";
	}
	if (N().dead) {
		return "NGX indisponible (voir le debut du journal)";
	}
	if (in.color.image == VK_NULL_HANDLE) {
		return "couleur d'entree introuvable";
	}
	if (in.depth.image == VK_NULL_HANDLE) {
		return "profondeur introuvable";
	}
	if (in.motion.image == VK_NULL_HANDLE) {
		return "vecteurs introuvables";
	}
	if (in.output.image == VK_NULL_HANDLE) {
		return "cible de sortie introuvable";
	}
	if (in.width == 0 || in.height == 0 || in.width > 8192 || in.height > 8192) {
		return "taille de rendu CB0 invalide";
	}
	if (in.color.width < in.width || in.color.height < in.height || in.depth.width < in.width ||
	    in.depth.height < in.height || in.motion.width < in.width || in.motion.height < in.height) {
		return "taille de rendu plus grande qu'une entree";
	}
	if (in.output.width < in.width || in.output.height < in.height) {
		return "sortie plus petite que le rendu";
	}
	if (!IsDepth32(in.depth.format)) {
		return "profondeur ni D32 ni D32S8";
	}
	if ((in.color.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 ||
	    (in.motion.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 ||
	    (in.depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
		return "entree sans usage de copie (TRANSFER_SRC)";
	}
	if ((in.output.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0) {
		return "cible de sortie sans usage de copie (TRANSFER_DST)";
	}
	if (in.history.image != VK_NULL_HANDLE &&
	    ((in.history.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0 || in.history.format != in.output.format ||
	     in.history.width != in.output.width || in.history.height != in.output.height)) {
		return "2e cible incompatible (l'appelant doit l'omettre)";
	}
	return nullptr;
#else
	(void)in;
	return "emulateur compile sans le SDK NGX (KYTY_NGX_SDK)";
#endif
}

bool Evaluate(GraphicContext& graphics, VkCommandBuffer cmd, const Inputs& in) {
#if KYTY_HAVE_NGX
	if (const char* why = Refuse(in)) {
		NoteFallback(why);
		return false;
	}
	auto&            n = N();
	std::scoped_lock lock(n.mutex);
	if (!InitNgx(graphics)) {
		NoteFallback("NGX indisponible");
		return false;
	}
	const uint32_t w      = in.width;
	const uint32_t h      = in.height;
	const uint32_t out_w  = in.output.width;
	const uint32_t out_h  = in.output.height;
	const Mode     mode   = GetMode();
	FeatureKey     key;
	key.width      = w;
	key.height     = h;
	key.out_width  = out_w;
	key.out_height = out_h;
	key.quality    = QualityFor(mode, w, out_w);
	key.flags      = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
	if (IsFloatColor(in.color.format)) {
		key.flags |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR;
	}
	if (n.mvec_jittered) {
		key.flags |= NVSDK_NGX_DLSS_Feature_Flags_MVJittered;
	}
	if (n.depth_inverted) {
		key.flags |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
	}
	if (n.auto_exposure) {
		key.flags |= NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
	}
	key.preset = n.preset;
	if (mode == Mode::Dlaa && (w != out_w || h != out_h)) {
		static bool said = false;
		if (!said) {
			said = true;
			Log("mode dlaa mais rendu %ux%u different de la sortie %ux%u : DLAA demande quand meme (une fois)", w, h,
			    out_w, out_h);
		}
	}

	ReleaseGraves(graphics, false);
	if (!EnsureImage(graphics, n.color, in.color.format, w, h, 0, "couleur") ||
	    !EnsureImage(graphics, n.motion, in.motion.format, w, h, 0, "vecteurs") ||
	    !EnsureImage(graphics, n.depth, VK_FORMAT_R32_SFLOAT, w, h, 0, "profondeur R32F") ||
	    !EnsureImage(graphics, n.output, in.output.format, out_w, out_h, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "sortie") ||
	    !EnsureStaging(graphics, VkDeviceSize {w} * h * 4)) {
		n.dead = true;
		Log("images de travail non creees : repli permanent");
		NoteFallback("images de travail non creees");
		return false;
	}
	if (!EnsureFeature(graphics, cmd, key)) {
		n.dead = true;
		Log("fonction DLSS non creee : repli permanent");
		NoteFallback("fonction DLSS non creee");
		return false;
	}

	// 1. Entrees : copies dans nos images (vues a nous, dispositions connues, sous-rectangle de rendu en 0,0).
	CopyGameToOwn(cmd, in.color, n.color, w, h);
	CopyGameToOwn(cmd, in.motion, n.motion, w, h);
	CopyDepth(cmd, in.depth, n.depth, n.staging, w, h);
	Barrier(cmd, n.output.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
	        0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);

	// 2. Evaluation.
	const int64_t now   = NowMs();
	const bool    reset = n.reset_next || n.last_eval_ms == 0 || now - n.last_eval_ms > 250;
	n.reset_next        = false;
	n.last_eval_ms      = now;
	NVSDK_NGX_Resource_VK color  = Resource(n.color, false);
	NVSDK_NGX_Resource_VK motion = Resource(n.motion, false);
	NVSDK_NGX_Resource_VK depth  = Resource(n.depth, false);
	NVSDK_NGX_Resource_VK output = Resource(n.output, true);
	NVSDK_NGX_VK_DLSS_Eval_Params eval {};
	eval.Feature.pInColor              = &color;
	eval.Feature.pInOutput             = &output;
	eval.Feature.InSharpness           = 0.0f;
	eval.pInDepth                      = &depth;
	eval.pInMotionVectors              = &motion;
	eval.InJitterOffsetX               = n.jitter_sign * in.jitter_uv[0] * static_cast<float>(w);
	eval.InJitterOffsetY               = n.jitter_sign * in.jitter_uv[1] * static_cast<float>(h);
	eval.InRenderSubrectDimensions     = {w, h};
	eval.InReset                       = reset ? 1 : 0;
	eval.InMVScaleX                    = n.mvec_sign * static_cast<float>(w);
	eval.InMVScaleY                    = n.mvec_sign * static_cast<float>(h);
	eval.InPreExposure                 = 1.0f;
	eval.InExposureScale               = 1.0f;
	NVSDK_NGX_Parameter_SetF(n.params, NVSDK_NGX_Parameter_Sharpness, 0.0f);
	const NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, n.feature, n.params, &eval);
	if (NVSDK_NGX_FAILED(r)) {
		char rt[32];
		static std::atomic<int> said {0};
		if (said.fetch_add(1) < 8) {
			Log("ECHEC NGX_VULKAN_EVALUATE_DLSS_EXT -> %s", ResultText(r, rt));
		}
		n.reset_next = true;
		NoteFallback("evaluation DLSS en echec");
		return false;
	}

	// 3. Resultat -> cible(s) du jeu.
	Barrier(cmd, n.output.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, VK_IMAGE_LAYOUT_GENERAL,
	        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	CopyOwnToGame(cmd, n.output, in.output);
	if (in.history.image != VK_NULL_HANDLE) {
		CopyOwnToGame(cmd, n.output, in.history);
	}
	n.evaluations++;

	if (n.last_log_ms == 0 || now - n.last_log_ms >= 5000) {
		Log("%llu evaluation(s) en %.1f s, %llu repli(s) au total ; rendu %ux%u -> %ux%u (%s), jitter (%.3f, %.3f) px%s%s",
		    static_cast<unsigned long long>(n.evaluations - n.logged_evaluations),
		    n.last_log_ms == 0 ? 0.0 : static_cast<double>(now - n.last_log_ms) / 1000.0,
		    static_cast<unsigned long long>(g_fallbacks.load()), w, h, out_w, out_h, QualityName(key.quality),
		    eval.InJitterOffsetX, eval.InJitterOffsetY, reset ? ", reinitialisation" : "",
		    in.history.image != VK_NULL_HANDLE ? ", 2e cible ecrite" : "");
		n.last_log_ms        = now;
		n.logged_evaluations = n.evaluations;
	}
	return true;
#else
	(void)graphics;
	(void)cmd;
	NoteFallback(Refuse(in));
	return false;
#endif
}

} // namespace Libs::Graphics::DlssSr
