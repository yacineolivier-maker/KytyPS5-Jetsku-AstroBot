#include "graphics/presentation/window/fsr3FrameGen.h"

#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "3rdparty_local/ffx_api/ffx_api.h"
#include "3rdparty_local/ffx_api/ffx_api_loader.h"
#include "3rdparty_local/ffx_api/ffx_framegeneration.h"
#include "3rdparty_local/ffx_api/vk/ffx_api_vk.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <string>

namespace Libs::Graphics::Fsr3 {

namespace {

struct Neutral {
	VkImage           image  = VK_NULL_HANDLE;
	VkDeviceMemory    memory = VK_NULL_HANDLE;
	VkImageCreateInfo info {};
};

struct State {
	bool          dll_tried = false;
	HMODULE       dll       = nullptr;
	ffxFunctions  f {};
	bool          active    = false;
	ffxContext    swapchain_ctx = nullptr;
	ffxContext    fg_ctx        = nullptr;
	ffxQueryDescSwapchainReplacementFunctionsVK repl {};
	VkDevice         device    = VK_NULL_HANDLE;
	VkPhysicalDevice physical  = VK_NULL_HANDLE;
	VkSwapchainKHR   swapchain = VK_NULL_HANDLE;
	VkExtent2D       extent {};
	Neutral          depth;
	Neutral          motion;
	bool             neutral_ready = false;
	uint64_t         frame_id      = 0;
	std::chrono::steady_clock::time_point last;
	GraphicContext*  graphics = nullptr;
	uint32_t         logged_errors = 0;

	// 30/11 (piste c) : entrees reelles du jeu. Les images game_* sont creees au premier relevé (fil de rendu),
	// a la taille d'affichage ; elles ne servent qu'une fois le premier relevé enregistre.
	Neutral        game_depth;  // R32F
	Neutral        game_motion; // format des vecteurs du jeu
	VkBuffer       staging     = VK_NULL_HANDLE;
	VkDeviceMemory staging_mem = VK_NULL_HANDLE;
	bool           inputs_ready  = false;
	bool           inputs_failed = false;
	std::mutex     mutex; // relevés (fil de rendu) / preparation (fil de presentation)
	float          camera[32] {};
	bool           camera_valid = false;
	struct Frame {
		bool     valid = false;
		uint32_t width = 0, height = 0;
		float    jitter[2] {};
		bool     camera = false;
		float    cam[32] {};
	};
	Frame    pending;       // dernier relevé, pas encore consomme
	Frame    last;          // dernier relevé consomme
	uint32_t stale     = 99; // presentations depuis le dernier relevé
	uint64_t captures  = 0;
	uint64_t prepared_real = 0;
	uint64_t prepared_neutral = 0;
};

State& S() {
	static State s;
	return s;
}

// Diagnostic des gels : etape FSR 3 en cours et instant de la derniere presentation aboutie. Un fil de
// surveillance ecrit l'etape bloquee si aucune presentation n'aboutit pendant 10 s.
enum class Stage : int { Aucune, CreationChaine, CreationContexte, Acquisition, Preparation, Presentation,
	                     DestructionContexte, DestructionChaine };
const char* StageName(int s) {
	static const char* names[] = {"aucune", "creation de la chaine", "creation du contexte", "acquisition d'image",
	                              "preparation", "presentation", "destruction du contexte", "destruction de la chaine"};
	return s >= 0 && s < 8 ? names[s] : "?";
}
std::atomic<int>     g_stage {0};
std::atomic<int64_t> g_stage_since {0};
std::atomic<int64_t> g_last_present {0};
int64_t NowMs() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}
struct StageScope {
	int previous;
	explicit StageScope(Stage s): previous(g_stage.exchange(static_cast<int>(s))) { g_stage_since = NowMs(); }
	~StageScope() {
		g_stage = previous;
		g_stage_since = NowMs();
	}
};
void StartWatchdog() {
	static std::atomic<bool> started {false};
	if (started.exchange(true)) {
		return;
	}
	g_last_present = NowMs();
	CreateThread(
	    nullptr, 0,
	    [](void*) -> DWORD {
		    SetThreadDescription(GetCurrentThread(), L"FSR3 surveillance");
		    int64_t reported_for = -1;
		    for (;;) {
			    Sleep(2000);
			    if (!S().active) {
				    continue;
			    }
			    const int64_t now  = NowMs();
			    const int64_t last = g_last_present.load();
			    if (now - last >= 10000 && reported_for != last) {
				    reported_for = last;
				    std::printf("FSR 3 : aucune presentation depuis %lld ms ; etape en cours : %s depuis %lld ms\n",
				                static_cast<long long>(now - last), StageName(g_stage.load()),
				                static_cast<long long>(now - g_stage_since.load()));
				    std::fflush(stdout);
			    }
		    }
	    },
	    nullptr, 0, nullptr);
}

void Log(const char* what, ffxReturnCode_t code) {
	auto& s = S();
	if (code != FFX_API_RETURN_OK && s.logged_errors++ < 16) {
		std::printf("FSR 3 : %s a echoue (code %u)\n", what, static_cast<unsigned>(code));
		std::fflush(stdout);
	}
}

bool LoadDll() {
	auto& s = S();
	if (s.dll_tried) {
		return s.dll != nullptr;
	}
	s.dll_tried = true;
	wchar_t path[MAX_PATH] {};
	GetModuleFileNameW(nullptr, path, MAX_PATH);
	std::wstring dir(path);
	dir = dir.substr(0, dir.find_last_of(L"\\/") + 1);
	s.dll = LoadLibraryW((dir + L"amd_fidelityfx_vk.dll").c_str());
	if (s.dll == nullptr) {
		std::printf("FSR 3 : amd_fidelityfx_vk.dll introuvable a cote de l'executable (erreur %lu)\n", GetLastError());
		return false;
	}
	ffxLoadFunctions(&s.f, s.dll);
	if (s.f.CreateContext == nullptr || s.f.Configure == nullptr || s.f.Dispatch == nullptr || s.f.Query == nullptr ||
	    s.f.DestroyContext == nullptr) {
		std::printf("FSR 3 : fonctions de l'API introuvables dans amd_fidelityfx_vk.dll\n");
		FreeLibrary(s.dll);
		s.dll = nullptr;
		return false;
	}
	return true;
}

uint32_t FindMemoryType(const GraphicContext& g, uint32_t bits, VkMemoryPropertyFlags flags) {
	const auto& props = g.physical_device_memory_properties;
	for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
		if ((bits & (1u << i)) != 0 &&
		    (static_cast<VkMemoryPropertyFlags>(props.memoryTypes[i].propertyFlags) & flags) == flags) {
			return i;
		}
	}
	return UINT32_MAX;
}

bool CreateNeutral(GraphicContext& g, Neutral& n, VkFormat format, VkExtent2D extent) {
	const auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	n.info                   = {};
	n.info.sType             = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	n.info.imageType         = VK_IMAGE_TYPE_2D;
	n.info.format            = format;
	n.info.extent            = {extent.width, extent.height, 1};
	n.info.mipLevels         = 1;
	n.info.arrayLayers       = 1;
	n.info.samples           = VK_SAMPLE_COUNT_1_BIT;
	n.info.tiling            = VK_IMAGE_TILING_OPTIMAL;
	n.info.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	n.info.sharingMode       = VK_SHARING_MODE_EXCLUSIVE;
	n.info.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
	const VkDevice device    = static_cast<VkDevice>(g.device);
	if (d.vkCreateImage(device, &n.info, nullptr, &n.image) != VK_SUCCESS) {
		return false;
	}
	VkMemoryRequirements req {};
	d.vkGetImageMemoryRequirements(device, n.image, &req);
	VkMemoryAllocateInfo alloc {};
	alloc.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize  = req.size;
	alloc.memoryTypeIndex = FindMemoryType(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (alloc.memoryTypeIndex == UINT32_MAX || d.vkAllocateMemory(device, &alloc, nullptr, &n.memory) != VK_SUCCESS) {
		return false;
	}
	return d.vkBindImageMemory(device, n.image, n.memory, 0) == VK_SUCCESS;
}

void DestroyNeutral(VkDevice device, Neutral& n) {
	const auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	if (n.image != VK_NULL_HANDLE) {
		d.vkDestroyImage(device, n.image, nullptr);
	}
	if (n.memory != VK_NULL_HANDLE) {
		d.vkFreeMemory(device, n.memory, nullptr);
	}
	n = {};
}

// Premier passage : les images neutres sont effacees (profondeur 1, mouvement 0) puis laissees en lecture.
void ClearNeutral(VkCommandBuffer cmd, Neutral& n, float value) {
	const auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	VkImageMemoryBarrier b {};
	b.sType                       = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask               = 0;
	b.dstAccessMask               = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.oldLayout                   = VK_IMAGE_LAYOUT_UNDEFINED;
	b.newLayout                   = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.srcQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
	b.image                       = n.image;
	b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	d.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
	                       nullptr, 1, &b);
	VkClearColorValue c {};
	c.float32[0] = value;
	d.vkCmdClearColorImage(cmd, n.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c, 1, &b.subresourceRange);
	b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	d.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
	                       nullptr, 1, &b);
}

// 30/11 : barriere d'image (relevé des entrees). Premiere et seconde portees larges (ALL_COMMANDS) : le relevé est
// rare (une fois par image) et doit s'ordonner avec ce que le jeu et FSR 3 font de ces images avant et apres.
void ImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                  VkAccessFlags src_access, VkAccessFlags dst_access) {
	VkImageMemoryBarrier b {};
	b.sType                       = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask               = src_access;
	b.dstAccessMask               = dst_access;
	b.oldLayout                   = from;
	b.newLayout                   = to;
	b.srcQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
	b.image                       = image;
	b.subresourceRange.aspectMask = aspect;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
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
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0,
	                                                   nullptr);
}

// Tampon intermediaire de la profondeur : une copie profondeur -> couleur directe demande VK_KHR_maintenance8.
bool CreateStaging(GraphicContext& g, VkDeviceSize size, VkBuffer& buffer, VkDeviceMemory& memory) {
	const auto&        d      = VULKAN_HPP_DEFAULT_DISPATCHER;
	const VkDevice     device = static_cast<VkDevice>(g.device);
	VkBufferCreateInfo info {};
	info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size        = size;
	info.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (d.vkCreateBuffer(device, &info, nullptr, &buffer) != VK_SUCCESS) {
		return false;
	}
	VkMemoryRequirements req {};
	d.vkGetBufferMemoryRequirements(device, buffer, &req);
	VkMemoryAllocateInfo alloc {};
	alloc.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize  = req.size;
	alloc.memoryTypeIndex = FindMemoryType(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (alloc.memoryTypeIndex == UINT32_MAX || d.vkAllocateMemory(device, &alloc, nullptr, &memory) != VK_SUCCESS) {
		return false;
	}
	return d.vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS;
}

bool IsDepth32(VkFormat f) {
	return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

// Le moteur Vulkan de FidelityFX charge toutes ses fonctions par vkGetDeviceProcAddr et en appelle certaines sans
// verifier qu'elles existent (vkGetBufferMemoryRequirements2KHR, ffx_vk.cpp:1663). Sur un peripherique ou
// l'extension n'est pas activee, le nom suffixe KHR revient nul alors que la fonction de base (Vulkan 1.1) existe :
// on la renvoie a sa place. Les fonctions de debogage facultatives absentes deviennent des fonctions vides.
VKAPI_ATTR void VKAPI_CALL NoopSetName(VkDevice, const VkDebugUtilsObjectNameInfoEXT*) {}
VKAPI_ATTR void VKAPI_CALL NoopLabel(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL NoopEndLabel(VkCommandBuffer) {}
VKAPI_ATTR void VKAPI_CALL NoopMarker2(VkCommandBuffer, VkPipelineStageFlags2, VkBuffer, VkDeviceSize, uint32_t) {}
VKAPI_ATTR void VKAPI_CALL NoopMarker(VkCommandBuffer, VkPipelineStageFlagBits, VkBuffer, VkDeviceSize, uint32_t) {}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL ProcAddr(VkDevice device, const char* name) {
	const auto real = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	if (auto f = real(device, name); f != nullptr) {
		return f;
	}
	const std::string n(name);
	for (const char* suffix: {"KHR", "EXT"}) {
		const size_t len = std::strlen(suffix);
		if (n.size() > len && n.compare(n.size() - len, len, suffix) == 0) {
			if (auto f = real(device, n.substr(0, n.size() - len).c_str()); f != nullptr) {
				return f;
			}
		}
	}
	if (n == "vkSetDebugUtilsObjectNameEXT") return reinterpret_cast<PFN_vkVoidFunction>(&NoopSetName);
	if (n == "vkCmdBeginDebugUtilsLabelEXT") return reinterpret_cast<PFN_vkVoidFunction>(&NoopLabel);
	if (n == "vkCmdEndDebugUtilsLabelEXT") return reinterpret_cast<PFN_vkVoidFunction>(&NoopEndLabel);
	if (n == "vkCmdWriteBufferMarker2AMD") return reinterpret_cast<PFN_vkVoidFunction>(&NoopMarker2);
	if (n == "vkCmdWriteBufferMarkerAMD") return reinterpret_cast<PFN_vkVoidFunction>(&NoopMarker);
	static int logged = 0;
	if (logged++ < 32) {
		std::printf("FSR 3 : fonction Vulkan absente : %s\n", name);
		std::fflush(stdout);
	}
	return nullptr;
}

// Soumissions de FSR 3 sur la file graphique de l'emulateur : depuis ses propres fils comme depuis la presentation.
// Vulkan exige qu'une file ne recoive jamais deux soumissions a la fois ; l'emulateur soumet sous queue_mutex
// (section critique, reentrante), FSR 3 doit donc le prendre aussi. Sans cela (submitFunc nul), FSR 3 soumettait
// en concurrence avec l'emulateur.
VkResult GameQueueSubmit(uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
	auto*             g = S().graphics;
	Common::LockGuard lock(g->queue_mutex);
	return VULKAN_HPP_DEFAULT_DISPATCHER.vkQueueSubmit(static_cast<VkQueue>(g->queue), count, submits, fence);
}

// Sonde : une acquisition ou une presentation FSR 3 de plus de 500 ms est notee (gel ou attente anormale).
struct SlowProbe {
	const char*                           what;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	~SlowProbe() {
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		if (ms > 500.0) {
			static int logged = 0;
			if (logged++ < 64) {
				std::printf("FSR 3 : %s a dure %.0f ms\n", what, ms);
				std::fflush(stdout);
			}
		}
	}
};

ffxReturnCode_t DispatchCallback(ffxDispatchDescFrameGeneration* params, void* user) {
	return S().f.Dispatch(static_cast<ffxContext*>(user), &params->header);
}

bool Flag(const char* name) {
	const char* v = std::getenv(name);
	return v != nullptr && std::strcmp(v, "1") == 0;
}

} // namespace

bool Requested() {
	static const bool requested = Flag("KYTY_FSR3_FG");
	return requested;
}

bool Active() {
	return S().active;
}

bool CreateSwapchain(GraphicContext& graphics, const VkSwapchainCreateInfoKHR& info, VkSwapchainKHR* swapchain) {
	auto& s = S();
	if (!Requested() || graphics.fsr_queue_base == 0 || !LoadDll()) {
		return false;
	}
	s.graphics = &graphics;
	s.device   = static_cast<VkDevice>(graphics.device);
	s.physical = static_cast<VkPhysicalDevice>(graphics.physical_device);

	ffxCreateContextDescFrameGenerationSwapChainVK desc {};
	desc.header.type        = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
	desc.physicalDevice     = s.physical;
	desc.device             = s.device;
	VkSwapchainKHR handle   = VK_NULL_HANDLE;
	desc.swapchain          = &handle;
	desc.allocator          = nullptr;
	desc.createInfo         = info;
	desc.createInfo.oldSwapchain = VK_NULL_HANDLE;
	desc.gameQueue          = {static_cast<VkQueue>(graphics.queue), graphics.queue_family, &GameQueueSubmit};
	desc.asyncComputeQueue  = {static_cast<VkQueue>(graphics.fsr_queues[0]), graphics.queue_family, nullptr};
	desc.presentQueue       = {static_cast<VkQueue>(graphics.fsr_queues[1]), graphics.queue_family, nullptr};
	desc.imageAcquireQueue  = {static_cast<VkQueue>(graphics.fsr_queues[2]), graphics.queue_family, nullptr};
	std::printf("FSR 3 : etape 1, chaine de presentation (files %p %p %p %p, getDeviceProcAddr %p)\n", static_cast<void*>(desc.gameQueue.queue), static_cast<void*>(desc.asyncComputeQueue.queue), static_cast<void*>(desc.presentQueue.queue), static_cast<void*>(desc.imageAcquireQueue.queue), reinterpret_cast<void*>(VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr));
	std::fflush(stdout);
	StartWatchdog();
	ffxReturnCode_t code;
	{
		const StageScope stage(Stage::CreationChaine);
		code = s.f.CreateContext(&s.swapchain_ctx, &desc.header, nullptr);
	}
	std::printf("FSR 3 : etape 1 terminee (code %u)\n", static_cast<unsigned>(code));
	std::fflush(stdout);
	if (code != FFX_API_RETURN_OK || handle == VK_NULL_HANDLE) {
		Log("la creation de la chaine de presentation", code);
		s.swapchain_ctx = nullptr;
		return false;
	}
	s.repl             = {};
	s.repl.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
	code               = s.f.Query(&s.swapchain_ctx, &s.repl.header);
	if (code != FFX_API_RETURN_OK || s.repl.pOutQueuePresentKHR == nullptr || s.repl.pOutAcquireNextImageKHR == nullptr ||
	    s.repl.pOutGetSwapchainImagesKHR == nullptr) {
		Log("la lecture des fonctions de remplacement", code);
		s.f.DestroyContext(&s.swapchain_ctx, nullptr);
		s.swapchain_ctx = nullptr;
		return false;
	}

	ffxCreateBackendVKDesc backend {};
	backend.header.type      = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
	backend.vkDevice         = s.device;
	backend.vkPhysicalDevice = s.physical;
	backend.vkDeviceProcAddr = &ProcAddr;
	ffxCreateContextDescFrameGeneration fg {};
	fg.header.type      = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
	fg.header.pNext     = &backend.header;
	// 30/11 (piste c) : les vecteurs du jeu contiennent le decalage d'image (la passe du jeu le retire elle-meme) ;
	// profondeur non inversee (plan proche a 0), KYTY_FSR3_FG_DEPTH_INVERTED=1 pour l'inverse.
	const char* inputs_env = std::getenv("KYTY_FSR3_FG_INPUTS");
	fg.flags               = inputs_env == nullptr || std::strcmp(inputs_env, "0") != 0
	                             ? static_cast<uint32_t>(FFX_FRAMEGENERATION_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION)
	                             : 0u;
	if (Flag("KYTY_FSR3_FG_DEPTH_INVERTED")) {
		fg.flags |= FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED;
	}
	fg.displaySize      = {info.imageExtent.width, info.imageExtent.height};
	fg.maxRenderSize    = {info.imageExtent.width, info.imageExtent.height};
	fg.backBufferFormat = ffxApiGetSurfaceFormatVK(info.imageFormat);
	std::printf("FSR 3 : etape 2, contexte de generation\n");
	std::fflush(stdout);
	{
		const StageScope stage(Stage::CreationContexte);
		code = s.f.CreateContext(&s.fg_ctx, &fg.header, nullptr);
	}
	std::printf("FSR 3 : etape 2 terminee (code %u)\n", static_cast<unsigned>(code));
	std::fflush(stdout);
	if (code != FFX_API_RETURN_OK) {
		Log("la creation du contexte de generation", code);
		s.fg_ctx = nullptr;
		s.f.DestroyContext(&s.swapchain_ctx, nullptr);
		s.swapchain_ctx = nullptr;
		return false;
	}

	std::printf("FSR 3 : etape 3, images neutres\n");
	std::fflush(stdout);
	s.extent = info.imageExtent;
	if (!CreateNeutral(graphics, s.depth, VK_FORMAT_R32_SFLOAT, s.extent) ||
	    !CreateNeutral(graphics, s.motion, VK_FORMAT_R16G16_SFLOAT, s.extent)) {
		std::printf("FSR 3 : images neutres non creees\n");
		DestroySwapchain(graphics);
		return false;
	}
	s.neutral_ready = false;
	s.swapchain     = handle;
	s.frame_id      = 0;
	s.last          = std::chrono::steady_clock::now();
	s.active        = true;
	*swapchain      = handle;
	std::printf("FSR 3 : generation d'images active (%ux%u), prototype sans vecteurs de mouvement du jeu\n",
	            info.imageExtent.width, info.imageExtent.height);
	std::fflush(stdout);
	return true;
}

void DestroySwapchain(GraphicContext& graphics) {
	auto& s = S();
	std::printf("FSR 3 : destruction de la chaine (recreation ou fermeture)\n");
	std::fflush(stdout);
	if (s.fg_ctx != nullptr) {
		const StageScope stage(Stage::DestructionContexte);
		s.f.DestroyContext(&s.fg_ctx, nullptr);
		s.fg_ctx = nullptr;
	}
	if (s.swapchain_ctx != nullptr) {
		// Detruit aussi la chaine de presentation qu'il a creee.
		const StageScope stage(Stage::DestructionChaine);
		s.f.DestroyContext(&s.swapchain_ctx, nullptr);
		s.swapchain_ctx = nullptr;
	}
	const VkDevice device = static_cast<VkDevice>(graphics.device);
	DestroyNeutral(device, s.depth);
	DestroyNeutral(device, s.motion);
	{
		std::scoped_lock lock(s.mutex);
		s.active = false; // plus aucun relevé ne commence
		DestroyNeutral(device, s.game_depth);
		DestroyNeutral(device, s.game_motion);
		if (s.staging != VK_NULL_HANDLE) {
			VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyBuffer(device, s.staging, nullptr);
		}
		if (s.staging_mem != VK_NULL_HANDLE) {
			VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(device, s.staging_mem, nullptr);
		}
		s.staging      = VK_NULL_HANDLE;
		s.staging_mem  = VK_NULL_HANDLE;
		s.inputs_ready = false;
		s.pending      = {};
		s.last         = {};
		s.stale        = 99;
	}
	s.swapchain = VK_NULL_HANDLE;
	s.active    = false;
}

VkResult GetSwapchainImages(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count, VkImage* images) {
	return S().repl.pOutGetSwapchainImagesKHR(device, swapchain, count, images);
}

VkResult AcquireNextImage(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore,
                          VkFence fence, uint32_t* index) {
	const SlowProbe  probe {"l'acquisition d'image"};
	const StageScope stage(Stage::Acquisition);
	return S().repl.pOutAcquireNextImageKHR(device, swapchain, timeout, semaphore, fence, index);
}

static std::atomic<double> g_displayed {0.0};
static std::atomic<double> g_game {0.0};

double DisplayedFps() {
	return g_displayed.load(std::memory_order_relaxed);
}

static std::atomic<int>     g_presents_done {0};
static std::atomic<int64_t> g_present_started {0}; // 0 : aucune presentation en cours

bool HoldWindowPump() {
	if (g_presents_done.load(std::memory_order_relaxed) >= 3) {
		return false;
	}
	const int64_t started = g_present_started.load(std::memory_order_relaxed);
	return started != 0 && NowMs() - started < 3000;
}

VkResult QueuePresent(VkQueue queue, const VkPresentInfoKHR* info) {
	auto& s = S();
	VkResult result;
	{
		const SlowProbe  probe {"la presentation"};
		const StageScope stage(Stage::Presentation);
		g_present_started = NowMs();
		result         = s.repl.pOutQueuePresentKHR(queue, info);
		g_present_started = 0;
		g_presents_done.fetch_add(1, std::memory_order_relaxed);
		g_last_present = NowMs();
	}
	// Toutes les 5 s : images affichees (presentations reelles de FSR 3) et images du jeu, par seconde.
	static auto     window_start = std::chrono::steady_clock::now();
	static uint64_t presents0 = 0, frames0 = 0;
	const auto      now = std::chrono::steady_clock::now();
	const double    sec = std::chrono::duration<double>(now - window_start).count();
	if (sec >= 1.0 && s.repl.pOutGetLastPresentCountFFXAPI != nullptr) {
		const uint64_t presents = s.repl.pOutGetLastPresentCountFFXAPI(s.swapchain);
		g_displayed = static_cast<double>(presents - presents0) / sec;
		g_game      = static_cast<double>(s.frame_id - frames0) / sec;
		static int ticks = 0;
		if (++ticks % 5 == 0) {
			std::printf("FSR 3 : %.1f images affichees/s, %.1f images du jeu/s\n", g_displayed.load(), g_game.load());
			std::fflush(stdout);
		}
		presents0    = presents;
		frames0      = s.frame_id;
		window_start = now;
	}
	return result;
}

bool InputsWanted() {
	static const bool wanted = [] {
		const char* v = std::getenv("KYTY_FSR3_FG_INPUTS");
		return v == nullptr || std::strcmp(v, "0") != 0;
	}();
	return wanted && S().active && !S().inputs_failed;
}

void NoteCamera(const float* projection_then_view) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	std::memcpy(s.camera, projection_then_view, sizeof(s.camera));
	s.camera_valid = true;
}

namespace {
void OnceNote(bool& done, const char* text) {
	if (!done) {
		done = true;
		std::printf("FSR 3 : %s\n", text);
		std::fflush(stdout);
	}
}
} // namespace

void CaptureInputs(VkCommandBuffer cmd, const GameImage& depth, const GameImage& motion, const float jitter_uv[2],
                   uint32_t width, uint32_t height) {
	auto& s = S();
	if (!InputsWanted()) {
		return;
	}
	static bool said_size = false, said_format = false, said_usage = false, said_motion = false;
	if (width == 0 || height == 0 || width > s.extent.width || height > s.extent.height || depth.width < width ||
	    depth.height < height || motion.width < width || motion.height < height) {
		OnceNote(said_size, "releve ignore : taille de rendu hors des images (une fois)");
		return;
	}
	if (!IsDepth32(depth.format)) {
		std::printf("FSR 3 : profondeur au format %d non prise en charge, entrees du jeu abandonnees\n",
		            static_cast<int>(depth.format));
		std::fflush(stdout);
		s.inputs_failed = true;
		return;
	}
	if ((depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 || (motion.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
		OnceNote(said_usage, "releve ignore : image du jeu sans usage de copie (une fois)");
		return;
	}
	std::scoped_lock lock(s.mutex);
	if (!s.active) {
		return;
	}
	if (!s.inputs_ready) {
		const bool ok =
		    CreateNeutral(*s.graphics, s.game_depth, VK_FORMAT_R32_SFLOAT, s.extent) &&
		    CreateNeutral(*s.graphics, s.game_motion, motion.format, s.extent) &&
		    CreateStaging(*s.graphics, VkDeviceSize {s.extent.width} * s.extent.height * 4, s.staging, s.staging_mem);
		if (!ok) {
			OnceNote(said_format, "images des entrees du jeu non creees, retour aux images neutres");
			s.inputs_failed = true;
			return;
		}
		s.inputs_ready = true;
		std::printf("FSR 3 : entrees du jeu en place (profondeur %d -> R32F, vecteurs %d, %ux%u)\n",
		            static_cast<int>(depth.format), static_cast<int>(motion.format), width, height);
		std::fflush(stdout);
	}
	if (motion.format != s.game_motion.info.format) {
		OnceNote(said_motion, "releve ignore : format des vecteurs change (une fois)");
		return;
	}
	const auto&      d = VULKAN_HPP_DEFAULT_DISPATCHER;
	const auto       depth_aspect = depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT
	                                    ? VkImageAspectFlags {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT}
	                                    : VkImageAspectFlags {VK_IMAGE_ASPECT_DEPTH_BIT};
	constexpr auto   ro  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	constexpr auto   src = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	constexpr auto   dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	VkBufferImageCopy to_buffer {};
	to_buffer.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
	to_buffer.imageExtent      = {width, height, 1};

	// Profondeur : image du jeu -> tampon -> R32F.
	BufferBarrier(cmd, s.staging, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	ImageBarrier(cmd, depth.image, depth_aspect, ro, src, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	d.vkCmdCopyImageToBuffer(cmd, depth.image, src, s.staging, 1, &to_buffer);
	ImageBarrier(cmd, depth.image, depth_aspect, src, ro, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
	BufferBarrier(cmd, s.staging, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	ImageBarrier(cmd, s.game_depth.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, dst, 0,
	             VK_ACCESS_TRANSFER_WRITE_BIT);
	VkBufferImageCopy to_image = to_buffer;
	to_image.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	d.vkCmdCopyBufferToImage(cmd, s.staging, s.game_depth.image, dst, 1, &to_image);
	ImageBarrier(cmd, s.game_depth.image, VK_IMAGE_ASPECT_COLOR_BIT, dst, ro, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_ACCESS_SHADER_READ_BIT);

	// Vecteurs : copie directe (meme format).
	ImageBarrier(cmd, motion.image, VK_IMAGE_ASPECT_COLOR_BIT, ro, src, VK_ACCESS_SHADER_READ_BIT,
	             VK_ACCESS_TRANSFER_READ_BIT);
	ImageBarrier(cmd, s.game_motion.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, dst, 0,
	             VK_ACCESS_TRANSFER_WRITE_BIT);
	VkImageCopy region {};
	region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.extent         = {width, height, 1};
	d.vkCmdCopyImage(cmd, motion.image, src, s.game_motion.image, dst, 1, &region);
	ImageBarrier(cmd, motion.image, VK_IMAGE_ASPECT_COLOR_BIT, src, ro, VK_ACCESS_TRANSFER_READ_BIT,
	             VK_ACCESS_SHADER_READ_BIT);
	ImageBarrier(cmd, s.game_motion.image, VK_IMAGE_ASPECT_COLOR_BIT, dst, ro, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_ACCESS_SHADER_READ_BIT);

	static const float jitter_sign = [] {
		const char* v = std::getenv("KYTY_FSR3_FG_JITTER_SIGN");
		return v != nullptr && std::strtof(v, nullptr) < 0.0f ? -1.0f : 1.0f;
	}();
	s.pending.valid     = true;
	s.pending.width     = width;
	s.pending.height    = height;
	s.pending.jitter[0] = jitter_sign * jitter_uv[0] * static_cast<float>(width);
	s.pending.jitter[1] = jitter_sign * jitter_uv[1] * static_cast<float>(height);
	s.pending.camera    = s.camera_valid;
	std::memcpy(s.pending.cam, s.camera, sizeof(s.pending.cam));
	s.camera_valid = false;
	s.captures++;
}

void PrepareFrame(VkCommandBuffer command) {
	auto& s = S();
	if (!s.active) {
		return;
	}
	const StageScope stage(Stage::Preparation);
	if (!s.neutral_ready) {
		ClearNeutral(command, s.depth, 1.0f);
		ClearNeutral(command, s.motion, 0.0f);
		s.neutral_ready = true;
	}
	const auto now   = std::chrono::steady_clock::now();
	const float ms   = std::chrono::duration<float, std::milli>(now - s.last).count();
	s.last           = now;
	static const bool debug = Flag("KYTY_FSR3_FG_DEBUG");

	ffxConfigureDescFrameGeneration cfg {};
	cfg.header.type                        = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
	cfg.swapChain                          = s.swapchain;
	cfg.presentCallback                    = nullptr;
	cfg.frameGenerationCallback            = DispatchCallback;
	cfg.frameGenerationCallbackUserContext = &s.fg_ctx;
	// Astro Bot PC (14/11, gel au 1er affichage : le fil « AMD FSR Presenter Thread » bloqué dans
	// NtDxgkSubmitPresentToHwQueue, le fil d'interpolation et videoOut en attente) : la génération
	// d'images n'est activée qu'après KYTY_FSR3_FG_WARMUP images réelles (défaut 300) ; avant, la
	// chaîne FSR 3 ne présente que les images du jeu.
	static const uint64_t warmup = [] {
		const char* v = std::getenv("KYTY_FSR3_FG_WARMUP");
		return v != nullptr && v[0] != 0 ? std::strtoull(v, nullptr, 10) : uint64_t {300};
	}();
	cfg.frameGenerationEnabled = s.frame_id >= warmup;
	static bool announced      = false;
	if (cfg.frameGenerationEnabled && !announced) {
		announced = true;
		std::printf("FSR 3 : generation d'images activee apres %llu images reelles (KYTY_FSR3_FG_WARMUP)\n",
		            static_cast<unsigned long long>(warmup));
		std::fflush(stdout);
	}
	cfg.allowAsyncWorkloads                = false;
	cfg.HUDLessColor                       = {};
	cfg.flags = debug ? (FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES | FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_RESET_INDICATORS)
	                  : 0u;
	cfg.onlyPresentGenerated   = false;
	cfg.generationRect         = {0, 0, static_cast<int32_t>(s.extent.width), static_cast<int32_t>(s.extent.height)};
	cfg.frameID                = s.frame_id;
	Log("la configuration", s.f.Configure(&s.fg_ctx, &cfg.header));

	ffxDispatchDescFrameGenerationPrepare prep {};
	prep.header.type             = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE;
	prep.frameID                 = s.frame_id;
	prep.flags                   = cfg.flags;
	prep.commandList             = command;
	prep.renderSize              = {s.extent.width, s.extent.height};
	prep.jitterOffset            = {0.0f, 0.0f};
	prep.motionVectorScale       = {1.0f, 1.0f};
	prep.frameTimeDelta          = ms;
	prep.cameraNear              = 0.1f;
	prep.cameraFar               = 1000.0f;
	prep.cameraFovAngleVertical  = 1.0f;
	prep.viewSpaceToMetersFactor = 1.0f;
	const Neutral* depth_image   = &s.depth;
	const Neutral* motion_image  = &s.motion;

	// 30/11 (piste c) : le dernier relevé du jeu s'il est frais (au plus 2 presentations sans nouveau relevé :
	// l'image du jeu est alors presentee une deuxieme fois), sinon les images neutres.
	ffxDispatchDescFrameGenerationPrepareCameraInfo camera {};
	{
		std::scoped_lock lock(s.mutex);
		if (s.pending.valid) {
			s.last          = s.pending;
			s.pending.valid = false;
			s.stale         = 0;
		} else if (s.stale < 99) {
			s.stale++;
		}
		if (s.inputs_ready && s.last.valid && s.stale <= 2) {
			const auto& f          = s.last;
			depth_image            = &s.game_depth;
			motion_image           = &s.game_motion;
			prep.renderSize        = {f.width, f.height};
			prep.jitterOffset      = {f.jitter[0], f.jitter[1]};
			// Vecteurs du jeu en UV, du precedent vers le courant ; FSR 3 les veut en pixels, du courant vers le precedent.
			prep.motionVectorScale = {-static_cast<float>(f.width), -static_cast<float>(f.height)};
			if (f.camera) {
				const float* p = f.cam;      // projection (lignes, vecteurs lignes)
				const float* v = f.cam + 16; // vue
				const float  a = p[10];
				const float  b = p[14];
				const float  n = a != 0.0f ? std::fabs(b / a) : 0.0f;
				const float  r = a + 1.0f != 0.0f ? std::fabs(b / (a + 1.0f)) : 0.0f;
				if (std::isfinite(n) && std::isfinite(r) && n > 0.0f && r > 0.0f) {
					prep.cameraNear = std::fmin(n, r);
					prep.cameraFar  = std::fmax(n, r);
				}
				if (p[5] > 0.0f) {
					prep.cameraFovAngleVertical = 2.0f * std::atan(1.0f / p[5]);
				}
				// Vue = rotation + translation : ses colonnes donnent les axes de la camera, et la position s'en deduit.
				camera.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_CAMERAINFO;
				for (int i = 0; i < 3; i++) {
					camera.cameraRight[i]    = v[i * 4 + 0];
					camera.cameraUp[i]       = v[i * 4 + 1];
					camera.cameraForward[i]  = -v[i * 4 + 2];
					camera.cameraPosition[i] = -(v[12] * v[i * 4 + 0] + v[13] * v[i * 4 + 1] + v[14] * v[i * 4 + 2]);
				}
				prep.header.pNext = &camera.header;
			}
			s.prepared_real++;
		} else {
			s.prepared_neutral++;
		}
		static auto said = std::chrono::steady_clock::now();
		if (now - said > std::chrono::seconds(10)) {
			said = now;
			std::printf("FSR 3 entrees : %llu releves, %llu preparations reelles, %llu neutres | %ux%u, decalage %.3f "
			            "%.3f px, pres %.3f loin %.1f, champ %.1f deg, camera %s\n",
			            static_cast<unsigned long long>(s.captures), static_cast<unsigned long long>(s.prepared_real),
			            static_cast<unsigned long long>(s.prepared_neutral), prep.renderSize.width,
			            prep.renderSize.height, static_cast<double>(prep.jitterOffset.x),
			            static_cast<double>(prep.jitterOffset.y), static_cast<double>(prep.cameraNear),
			            static_cast<double>(prep.cameraFar),
			            static_cast<double>(prep.cameraFovAngleVertical * 57.29578f),
			            prep.header.pNext != nullptr ? "oui" : "non");
			std::fflush(stdout);
		}
	}
	prep.depth         = ffxApiGetResourceVK(reinterpret_cast<void*>(depth_image->image),
                                     ffxApiGetImageResourceDescriptionVK(depth_image->image, depth_image->info, 0),
                                     FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
	prep.motionVectors = ffxApiGetResourceVK(reinterpret_cast<void*>(motion_image->image),
	                                         ffxApiGetImageResourceDescriptionVK(motion_image->image, motion_image->info, 0),
	                                         FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
	Log("la preparation", s.f.Dispatch(&s.fg_ctx, &prep.header));
	s.frame_id++;
}

} // namespace Libs::Graphics::Fsr3
