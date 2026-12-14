// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0).
// En-tetes Streamline (MIT, NVIDIA) : 3rdparty_local/streamline (v2.14.16).
// Idees tirees de vodka (GPL-3.0), aucun code repris. Voir dlssgFrameGen.h.

#include "graphics/presentation/window/dlssgFrameGen.h"

#include "common/logging/log.h"
#include "common/subsystems.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/presentation/window/frameGenInputs.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <tlhelp32.h>
#include <vulkan/vulkan_win32.h>

#include "3rdparty_local/streamline/sl.h"
#include "3rdparty_local/streamline/sl_consts.h"
#include "3rdparty_local/streamline/sl_dlss_g.h"
#include "3rdparty_local/streamline/sl_helpers.h"
#include "3rdparty_local/streamline/sl_helpers_vk.h"
#include "3rdparty_local/streamline/sl_pcl.h"
#include "3rdparty_local/streamline/sl_reflex.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace Libs::Graphics::Dlssg {

namespace {

// GUID propre au portage (NGX exige projectId + engineVersion sans identifiant d'application NVIDIA).
constexpr const char* kProjectId     = "a3f6c2d1-58b4-4e07-9d2a-7c1e5b90f4a6";
constexpr const char* kEngineVersion = "1.0";

struct Requirements {
	std::vector<std::string> instance_extensions;
	std::vector<std::string> device_extensions;
	std::vector<std::string> features12;
	std::vector<std::string> features13;
	uint32_t                 graphics_queues     = 0;
	uint32_t                 compute_queues      = 0;
	uint32_t                 optical_flow_queues = 0;
};

struct State {
	bool         tried      = false;
	bool         dll_loaded = false; // sl.interposer charge : sortie par TerminateProcess
	bool         loaded     = false; // slInit reussi
	bool         active     = false; // DLSS-G pris en charge, chaine par Streamline
	std::wstring dir;
	std::wstring log_dir;
	Requirements req;
	QueuePlan    plan;
	bool         plan_valid = false;

	PFun_slInit*                   sl_init          = nullptr;
	PFun_slGetFeatureRequirements* sl_requirements  = nullptr;
	PFun_slSetVulkanInfo*          sl_vulkan_info   = nullptr;
	PFun_slIsFeatureSupported*     sl_supported     = nullptr;
	PFun_slGetFeatureFunction*     sl_function      = nullptr;
	PFun_slGetNewFrameToken*       sl_new_token     = nullptr;
	PFun_slSetConstants*           sl_constants     = nullptr;
	PFun_slSetTagForFrame*         sl_tag           = nullptr;
	PFun_slDLSSGSetOptions*        sl_dlssg_options = nullptr;
	PFun_slDLSSGGetState*          sl_dlssg_state   = nullptr;
	PFun_slReflexSetOptions*       sl_reflex_options = nullptr;
	PFun_slReflexSleep*            sl_reflex_sleep  = nullptr;
	PFun_slPCLSetMarker*           sl_marker        = nullptr;
	PFN_vkGetDeviceProcAddr        gdpa             = nullptr;
	PFN_vkGetInstanceProcAddr      gipa             = nullptr;

	PFN_vkCreateSwapchainKHR    create_swapchain  = nullptr;
	PFN_vkDestroySwapchainKHR   destroy_swapchain = nullptr;
	PFN_vkGetSwapchainImagesKHR swapchain_images  = nullptr;
	PFN_vkAcquireNextImageKHR   acquire           = nullptr;
	PFN_vkQueuePresentKHR       present           = nullptr;
	PFN_vkDeviceWaitIdle        device_wait_idle  = nullptr; // crochet obligatoire de Streamline (vide ses files)
	HWND                        hwnd              = nullptr; // fenetre de la surface (DLSS-G exige qu'elle ait le focus)
	std::chrono::steady_clock::time_point last_focus_check {};
	uint64_t                    focus_lost        = 0;       // battements ou la fenetre n'avait pas le focus
	uint64_t                    focus_given       = 0;       // SetForegroundWindow faits (fenetre de notre processus)
	bool                        focus_ok          = true;    // dernier etat vu (regle de Streamline)
	HWND                        focus_logged_fg   = nullptr; // dernier premier plan journalise
	std::chrono::steady_clock::time_point focus_logged_at {};
	bool                        focus_start_done  = false;   // premier plan donne au debut de la generation
	uint64_t                    options_resent    = 0;       // slDLSSGSetOptions(on) renvoyes (focus revenu, 1x)
	std::chrono::steady_clock::time_point one_since {};      // debut de la serie on avec 1 image presentee
	PFN_vkCreateWin32SurfaceKHR create_surface    = nullptr;
	PFN_vkDestroySurfaceKHR     destroy_surface   = nullptr;

	// Par image (fil de presentation).
	FrameGenInputs::Capture capture {"DLSS-G", VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true};
	uint32_t                frame_index   = 0;
	sl::FrameToken*         token         = nullptr;
	bool                    token_used    = true; // le jeton courant a deja ete presente
	uint32_t                frames_to_generate = 1;
	uint32_t                image_count   = 0;
	VkExtent2D              extent {};
	sl::DLSSGMode           mode_sent     = sl::DLSSGMode::eCount; // aucune option envoyee
	bool                    options_dirty = true;
	bool                    prev_camera_valid = false;
	float                   prev_cam[32] {};
	bool                    was_on        = false;
	uint32_t                missing       = 0;     // images du jeu de suite sans releve frais
	FrameGenInputs::Frame   last_frame {};         // dernier releve frais (repris pendant la tolerance)
	bool                    last_frame_valid = false;

	// Compteurs du journal.
	uint64_t game_frames     = 0;
	uint64_t frames_on       = 0;
	uint64_t frames_off      = 0;
	uint64_t presented       = 0;
	uint64_t generated       = 0;
	uint64_t tag_failures    = 0;
	uint32_t last_status     = 0;
	uint64_t last_vram       = 0;
	// Battement de 10 s (remis a zero a chaque battement, sauf les totaux ci-dessus).
	uint64_t hb_presents       = 0; // presentations passees par le mandataire vkQueuePresentKHR de Streamline
	uint64_t hb_present_errors = 0; // resultats VkResult non VK_SUCCESS du mandataire
	uint64_t hb_options        = 0; // appels slDLSSGSetOptions
	uint64_t hb_options_on     = 0; //   dont mode eOn
	uint64_t hb_tags_ok        = 0; // slSetTagForFrame acceptes
	uint64_t hb_tags_bad       = 0; // slSetTagForFrame refuses
	uint64_t hb_no_inputs      = 0; // images sans releve (ni frais ni repris)
	uint64_t hb_reused         = 0; // images ou le dernier releve est repris (tolerance)
	uint64_t hb_sl_errors      = 0; // autres sl::Result non eOk (jeton, constantes, etat, options)
	uint64_t hb_frames_sum     = 0; // somme de numFramesActuallyPresented
	uint32_t hb_frames_max     = 0;
	uint32_t last_frames_presented = 0;
	std::string last_error;         // derniere fonction Streamline en echec et son resultat
	sl::DLSSGMode last_mode_sent = sl::DLSSGMode::eOff;
	std::chrono::steady_clock::time_point last_log = std::chrono::steady_clock::now();
};

State& S() {
	static State s;
	return s;
}

const char* Env(const char* name) {
	const char* v = std::getenv(name);
	return v != nullptr && v[0] != '\0' ? v : nullptr;
}

bool EnvIs(const char* name, const char* value) {
	const char* v = Env(name);
	return v != nullptr && std::strcmp(v, value) == 0;
}

float EnvSign(const char* name, float def) {
	const char* v = Env(name);
	if (v == nullptr) {
		return def;
	}
	return std::strtof(v, nullptr) < 0.0f ? -1.0f : 1.0f;
}

std::wstring ExeDir();

// Journal fichier <dossier de l'executable>\_DLSSG\dlssg.log (ajout, en-tete de session) : la console n'est pas
// conservee par le lanceur.
void WriteFile(const char* line) {
	static std::mutex mutex;
	static FILE*      file   = nullptr;
	static bool       opened = false;
	std::scoped_lock  lock(mutex);
	if (!opened) {
		opened                 = true;
		const std::wstring dir = ExeDir() + L"_DLSSG";
		CreateDirectoryW(dir.c_str(), nullptr);
		file = _wfopen((dir + L"\\dlssg.log").c_str(), L"ab");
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
	std::fprintf(file, "[%02u:%02u:%02u.%03u] %s\r\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, line);
	std::fflush(file);
}

void Say(const char* fmt, ...) {
	char    buffer[1024];
	va_list args;
	va_start(args, fmt);
	std::vsnprintf(buffer, sizeof(buffer), fmt, args);
	va_end(args);
	std::printf("DLSS-G : %s\n", buffer);
	std::fflush(stdout);
	WriteFile((std::string("DLSS-G : ") + buffer).c_str());
}

// Resultat Streamline non eOk : compte et garde le dernier (battement), journal des 32 premiers.
void NoteSlError(const char* what, sl::Result r) {
	auto& s = S();
	s.hb_sl_errors++;
	s.last_error = std::string(what) + " -> " + sl::getResultAsStr(r);
	static std::atomic<int> logged {0};
	if (logged.fetch_add(1) < 32) {
		Say("%s -> %s", what, sl::getResultAsStr(r));
	}
}

std::wstring Widen(const char* s) {
	const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
	std::wstring out(n > 0 ? n - 1 : 0, L'\0');
	if (n > 0) {
		MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), n);
	}
	return out;
}

std::string Narrow(const std::wstring& s) {
	const int n = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, nullptr, 0, nullptr, nullptr);
	std::string out(n > 0 ? n - 1 : 0, '\0');
	if (n > 0) {
		WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, out.data(), n, nullptr, nullptr);
	}
	return out;
}

std::wstring ExeDir() {
	wchar_t path[MAX_PATH] {};
	GetModuleFileNameW(nullptr, path, MAX_PATH);
	std::wstring dir(path);
	return dir.substr(0, dir.find_last_of(L"\\/") + 1);
}

// Journal de Streamline : le fichier sl.log (pathToLogsAndData) garde tout ; les avertissements et erreurs passent
// aussi sur la console (au plus 200).
void SlLog(sl::LogType type, const char* message) {
	if (message == nullptr || type == sl::LogType::eInfo) {
		return;
	}
	static std::atomic<int> count {0};
	if (count.fetch_add(1) >= 200) {
		return;
	}
	std::string text(message);
	while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
		text.pop_back();
	}
	std::printf("DLSS-G [SL %s] %s\n", type == sl::LogType::eError ? "erreur" : "avert.", text.c_str());
	std::fflush(stdout);
	WriteFile((std::string("DLSS-G [SL ") + (type == sl::LogType::eError ? "erreur" : "avert.") + "] " + text).c_str());
}

template <typename T>
bool Resolve(HMODULE module, const char* name, T*& out) {
	out = reinterpret_cast<T*>(GetProcAddress(module, name));
	if (out == nullptr) {
		Say("fonction %s introuvable dans sl.interposer.dll", name);
		return false;
	}
	return true;
}

template <typename T>
bool FeatureFunction(sl::Feature feature, const char* name, T*& out) {
	void* f = nullptr;
	const sl::Result r = S().sl_function(feature, name, f);
	out                = reinterpret_cast<T*>(f);
	if (r != sl::Result::eOk || f == nullptr) {
		Say("slGetFeatureFunction(%s) -> %s", name, sl::getResultAsStr(r));
		return false;
	}
	return true;
}

bool Has(const std::vector<vk::ExtensionProperties>& available, const char* name) {
	for (const auto& e: available) {
		if (std::strcmp(e.extensionName, name) == 0) {
			return true;
		}
	}
	return false;
}

bool Has(const std::vector<const char*>& list, const char* name) {
	for (const auto* e: list) {
		if (std::strcmp(e, name) == 0) {
			return true;
		}
	}
	return false;
}

std::string StatusText(uint32_t status) {
	if (status == 0) {
		return "ok";
	}
	std::string s;
	const auto add = [&](uint32_t bit, const char* text) {
		if ((status & bit) != 0) {
			s += s.empty() ? "" : ", ";
			s += text;
		}
	};
	add(static_cast<uint32_t>(sl::DLSSGStatus::eFailResolutionTooLow), "resolution trop basse");
	add(static_cast<uint32_t>(sl::DLSSGStatus::eFailReflexNotDetectedAtRuntime), "Reflex non detecte");
	add(static_cast<uint32_t>(sl::DLSSGStatus::eFailHDRFormatNotSupported), "format HDR refuse");
	add(static_cast<uint32_t>(sl::DLSSGStatus::eFailCommonConstantsInvalid), "constantes invalides");
	add(static_cast<uint32_t>(sl::DLSSGStatus::eFailGetCurrentBackBufferIndexNotCalled), "index d'image non demande");
	return s.empty() ? "autre" : s;
}

void Marker(sl::PCLMarker marker) {
	auto& s = S();
	if (s.sl_marker != nullptr && s.token != nullptr) {
		s.sl_marker(marker, *s.token);
	}
}

// Matrices 4x4 en lignes (vecteurs lignes, comme le jeu et Streamline).
using Mat = float[16];

void Identity(float* m) {
	for (int i = 0; i < 16; i++) {
		m[i] = (i % 5 == 0) ? 1.0f : 0.0f;
	}
}

void Multiply(const float* a, const float* b, float* out) {
	float r[16];
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 4; j++) {
			float sum = 0.0f;
			for (int k = 0; k < 4; k++) {
				sum += a[i * 4 + k] * b[k * 4 + j];
			}
			r[i * 4 + j] = sum;
		}
	}
	std::memcpy(out, r, sizeof(r));
}

// Inversion de Gauss-Jordan avec pivot partiel ; faux si singuliere (out = identite).
bool Invert(const float* in, float* out) {
	double a[4][8];
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 4; j++) {
			a[i][j]     = in[i * 4 + j];
			a[i][j + 4] = i == j ? 1.0 : 0.0;
		}
	}
	for (int c = 0; c < 4; c++) {
		int pivot = c;
		for (int r = c + 1; r < 4; r++) {
			if (std::fabs(a[r][c]) > std::fabs(a[pivot][c])) {
				pivot = r;
			}
		}
		if (std::fabs(a[pivot][c]) < 1e-12) {
			Identity(out);
			return false;
		}
		if (pivot != c) {
			for (int j = 0; j < 8; j++) {
				std::swap(a[c][j], a[pivot][j]);
			}
		}
		const double inv = 1.0 / a[c][c];
		for (int j = 0; j < 8; j++) {
			a[c][j] *= inv;
		}
		for (int r = 0; r < 4; r++) {
			if (r != c && a[r][c] != 0.0) {
				const double f = a[r][c];
				for (int j = 0; j < 8; j++) {
					a[r][j] -= f * a[c][j];
				}
			}
		}
	}
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 4; j++) {
			out[i * 4 + j] = static_cast<float>(a[i][j + 4]);
		}
	}
	return true;
}

void ToSl(const float* m, sl::float4x4& out) {
	for (int i = 0; i < 4; i++) {
		out.row[i] = sl::float4(m[i * 4 + 0], m[i * 4 + 1], m[i * 4 + 2], m[i * 4 + 3]);
	}
}

// Constantes communes de l'image (voir FSR 3 pour la lecture de la camera, memes conventions).
void FillConstants(sl::Constants& c, const FrameGenInputs::Frame* f, bool reset) {
	auto& s = S();
	Mat   identity;
	Identity(identity);
	ToSl(identity, c.cameraViewToClip);
	ToSl(identity, c.clipToCameraView);
	ToSl(identity, c.clipToLensClip);
	ToSl(identity, c.clipToPrevClip);
	ToSl(identity, c.prevClipToClip);
	c.jitterOffset        = {0.0f, 0.0f};
	c.mvecScale           = {1.0f, 1.0f};
	c.cameraPinholeOffset = {0.0f, 0.0f};
	c.cameraPos           = {0.0f, 0.0f, 0.0f};
	c.cameraUp            = {0.0f, 1.0f, 0.0f};
	c.cameraRight         = {1.0f, 0.0f, 0.0f};
	c.cameraFwd           = {0.0f, 0.0f, 1.0f};
	c.cameraNear          = 0.1f;
	c.cameraFar           = 1000.0f;
	c.cameraFOV           = 1.0f;
	c.cameraAspectRatio   = s.extent.height != 0 ? static_cast<float>(s.extent.width) / static_cast<float>(s.extent.height)
	                                             : 16.0f / 9.0f;
	c.motionVectorsInvalidValue = 0.0f;
	c.depthInverted          = EnvIs("KYTY_DLSSG_DEPTH_INVERTED", "1") ? sl::Boolean::eTrue : sl::Boolean::eFalse;
	c.cameraMotionIncluded   = sl::Boolean::eTrue;
	c.motionVectors3D        = sl::Boolean::eFalse;
	c.reset                  = reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
	c.orthographicProjection = sl::Boolean::eFalse;
	c.motionVectorsDilated   = sl::Boolean::eFalse;
	c.motionVectorsJittered  = EnvIs("KYTY_DLSSG_MVEC_JITTERED", "0") ? sl::Boolean::eFalse : sl::Boolean::eTrue;
	if (f == nullptr) {
		return;
	}
	static const float jitter_sign = EnvSign("KYTY_DLSSG_JITTER_SIGN", 1.0f);
	static const float mvec_sign   = EnvSign("KYTY_DLSSG_MVEC_SIGN", -1.0f);
	// Decalage en pixels de rendu ; vecteurs du jeu en UV du precedent vers le courant, Streamline les veut
	// normalises (fraction de l'ecran) du courant vers le precedent.
	c.jitterOffset = {jitter_sign * f->jitter_uv[0] * static_cast<float>(f->width),
	                  jitter_sign * f->jitter_uv[1] * static_cast<float>(f->height)};
	c.mvecScale    = {mvec_sign, mvec_sign};
	if (!f->camera) {
		return;
	}
	const float* p = f->cam;
	const float* v = f->cam + 16;
	Mat          inv_p, inv_v;
	ToSl(p, c.cameraViewToClip);
	Invert(p, inv_p);
	ToSl(inv_p, c.clipToCameraView);
	if (s.prev_camera_valid && !reset) {
		// clip courant -> vue courante -> monde -> vue precedente -> clip precedent.
		Mat m;
		Invert(v, inv_v);
		Multiply(inv_p, inv_v, m);
		Multiply(m, s.prev_cam + 16, m);
		Multiply(m, s.prev_cam, m);
		ToSl(m, c.clipToPrevClip);
		Mat back;
		Invert(m, back);
		ToSl(back, c.prevClipToClip);
	}
	const float a = p[10];
	const float b = p[14];
	const float n = a != 0.0f ? std::fabs(b / a) : 0.0f;
	const float r = a + 1.0f != 0.0f ? std::fabs(b / (a + 1.0f)) : 0.0f;
	if (std::isfinite(n) && std::isfinite(r) && n > 0.0f && r > 0.0f) {
		c.cameraNear = std::fmin(n, r);
		c.cameraFar  = std::fmax(n, r);
	}
	if (p[5] > 0.0f) {
		c.cameraFOV = 2.0f * std::atan(1.0f / p[5]);
	}
	if (p[0] > 0.0f && p[5] > 0.0f) {
		c.cameraAspectRatio = p[5] / p[0];
	}
	c.cameraRight = {v[0], v[4], v[8]};
	c.cameraUp    = {v[1], v[5], v[9]};
	c.cameraFwd   = {-v[2], -v[6], -v[10]};
	for (int i = 0; i < 3; i++) {
		const float pos = -(v[12] * v[i * 4 + 0] + v[13] * v[i * 4 + 1] + v[14] * v[i * 4 + 2]);
		(i == 0 ? c.cameraPos.x : i == 1 ? c.cameraPos.y : c.cameraPos.z) = pos;
	}
}

void SendOptions(sl::DLSSGMode mode) {
	auto& s = S();
	if (!s.options_dirty && mode == s.mode_sent) {
		return;
	}
	sl::DLSSGOptions o {};
	o.mode                = mode;
	o.numFramesToGenerate = s.frames_to_generate;
	o.flags               = sl::DLSSGFlags::eRetainResourcesWhenOff;
	o.numBackBuffers      = s.image_count;
	o.colorWidth          = s.extent.width;
	o.colorHeight         = s.extent.height;
	o.mvecDepthWidth      = s.extent.width;
	o.mvecDepthHeight     = s.extent.height;
	const sl::Result r    = s.sl_dlssg_options(sl::ViewportHandle(0), o);
	s.hb_options++;
	if (mode == sl::DLSSGMode::eOn) {
		s.hb_options_on++;
	}
	s.last_mode_sent = mode;
	if (r != sl::Result::eOk) {
		NoteSlError("slDLSSGSetOptions", r);
	}
	static int logged     = 0;
	if (logged++ < 32) {
		Say("slDLSSGSetOptions(%s, %u image(s) generee(s)) -> %s", mode == sl::DLSSGMode::eOn ? "on" : "off",
		    s.frames_to_generate, sl::getResultAsStr(r));
	}
	s.mode_sent     = mode;
	s.options_dirty = false;
}

std::string WindowText(HWND w) {
	if (w == nullptr) {
		return "aucune";
	}
	char  title[128] {}, cls[96] {};
	DWORD pid = 0;
	GetWindowTextA(w, title, sizeof(title));
	GetClassNameA(w, cls, sizeof(cls));
	GetWindowThreadProcessId(w, &pid);
	char out[384];
	std::snprintf(out, sizeof(out), "%p classe \"%s\" titre \"%s\" pid %lu%s", static_cast<void*>(w), cls, title, pid,
	              pid == GetCurrentProcessId() ? " (ce processus)" : "");
	return out;
}

DWORD WindowPid(HWND w) {
	DWORD pid = 0;
	if (w != nullptr) {
		GetWindowThreadProcessId(w, &pid);
	}
	return pid;
}

// Processus parent (meme recherche que Streamline, sl.extra/extra.cpp hasFocus).
DWORD ParentPid() {
	static const DWORD parent = [] {
		DWORD          result = 0;
		HANDLE         h      = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
		PROCESSENTRY32 e {};
		e.dwSize = sizeof(e);
		if (h != INVALID_HANDLE_VALUE) {
			if (Process32First(h, &e)) {
				do {
					if (e.th32ProcessID == GetCurrentProcessId()) {
						result = e.th32ParentProcessID;
						break;
					}
				} while (Process32Next(h, &e));
			}
			CloseHandle(h);
		}
		return result;
	}();
	return parent;
}

// Regle exacte de Streamline (source sl.extra/extra.cpp, hasFocus, utilisee par DLSS-G pour « window not focused ») :
// le processus de GetForegroundWindow() doit etre ce processus ou son parent. La fenetre de la chaine n'est PAS
// comparee : seule compte la fenetre de premier plan (de niveau superieur).
bool SlHasFocus(HWND fg) {
	const DWORD pid = WindowPid(fg);
	return pid == GetCurrentProcessId() || (pid != 0 && pid == ParentPid());
}

// Parenté de la fenetre du jeu (GetParent, GA_ROOT, GA_ROOTOWNER, pid de chacune) ; signale l'ancrage dans la
// fenetre d'un autre processus (ex. SetParent par le deck ZETA) : le premier plan est alors celui de ce processus.
std::string Lineage(HWND w) {
	if (w == nullptr) {
		return "fenetre du jeu inconnue";
	}
	HWND parent = GetParent(w);
	HWND root   = GetAncestor(w, GA_ROOT);
	HWND owner  = GetAncestor(w, GA_ROOTOWNER);
	char out[512];
	std::snprintf(out, sizeof(out), "jeu %p (pid %lu) parent %p (pid %lu) racine %p (pid %lu) racine-proprietaire %p (pid %lu) ; "
	              "processus parent %lu",
	              static_cast<void*>(w), WindowPid(w), static_cast<void*>(parent), WindowPid(parent),
	              static_cast<void*>(root), WindowPid(root), static_cast<void*>(owner), WindowPid(owner), ParentPid());
	std::string text(out);
	const DWORD me = GetCurrentProcessId();
	for (HWND a: {root, owner}) {
		const DWORD pid = WindowPid(a);
		if (a != nullptr && pid != 0 && pid != me) {
			text += " ; FENETRE ANCREE dans " + WindowText(a) +
			        (pid == ParentPid() ? " (processus parent : Streamline le compte comme focus)"
			                            : " (autre processus : DLSS-G ne verra jamais le focus tant qu'elle y est)");
			break;
		}
	}
	return text;
}

// Premier plan donne une fois au debut de la generation (KYTY_DLSSG_FOCUS_START, defaut 1) : astuce Alt +
// AttachThreadInput, sur la racine de la fenetre du jeu si elle est de ce processus (rien si ancree ailleurs).
void ForceForegroundOnce() {
	auto& s = S();
	if (s.focus_start_done || s.hwnd == nullptr) {
		return;
	}
	s.focus_start_done = true;
	if (EnvIs("KYTY_DLSSG_FOCUS_START", "0")) {
		Say("premier plan au demarrage : non (KYTY_DLSSG_FOCUS_START=0) ; %s", Lineage(s.hwnd).c_str());
		return;
	}
	HWND target = GetAncestor(s.hwnd, GA_ROOT);
	if (target == nullptr) {
		target = s.hwnd;
	}
	if (WindowPid(target) != GetCurrentProcessId()) {
		Say("premier plan au demarrage : rien fait, %s", Lineage(s.hwnd).c_str());
		return;
	}
	HWND        fg        = GetForegroundWindow();
	const DWORD fg_thread = fg != nullptr ? GetWindowThreadProcessId(fg, nullptr) : 0;
	const DWORD my_thread = GetCurrentThreadId();
	const bool  attached  = fg_thread != 0 && fg_thread != my_thread && AttachThreadInput(my_thread, fg_thread, TRUE) != FALSE;
	AllowSetForegroundWindow(ASFW_ANY);
	// Alt enfonce puis relache : Windows autorise alors SetForegroundWindow depuis ce processus.
	keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0);
	keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0);
	if (IsIconic(target)) {
		ShowWindow(target, SW_RESTORE);
	}
	BringWindowToTop(target);
	const BOOL ok = SetForegroundWindow(target);
	SetFocus(s.hwnd);
	if (attached) {
		AttachThreadInput(my_thread, fg_thread, FALSE);
	}
	HWND now = GetForegroundWindow();
	Say("premier plan au demarrage de la generation : SetForegroundWindow -> %d ; avant %s ; apres %s (focus Streamline %s) ; %s",
	    ok, WindowText(fg).c_str(), WindowText(now).c_str(), SlHasFocus(now) ? "oui" : "NON", Lineage(s.hwnd).c_str());
}

// DLSS-G se coupe quand la fenetre de premier plan n'est ni de ce processus ni de son parent (sl.log, essais du
// 14/12 : « dlfgPresent.cpp:2549 shouldInterpolate DLSS-G disabled: window not focused »). Controle toutes les 2 s
// pendant la generation : journal a chaque changement de premier plan (et toutes les 30 s s'il reste perdu) ; si le
// premier plan est une fenetre de ce processus, il est rendu a la fenetre du jeu (KYTY_DLSSG_FOCUS=0 : journal
// seulement) ; jamais pris a une autre application. Focus revenu : slDLSSGSetOptions(on) renvoye.
void CheckFocus() {
	auto& s = S();
	if (s.hwnd == nullptr) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last_focus_check < std::chrono::seconds(2)) {
		return;
	}
	s.last_focus_check = now;
	HWND       fg      = GetForegroundWindow();
	const bool focused = SlHasFocus(fg);
	if (focused) {
		if (!s.focus_ok) {
			Say("focus revenu (premier plan %s) : slDLSSGSetOptions(on) renvoye ; %s", WindowText(fg).c_str(),
			    Lineage(s.hwnd).c_str());
			s.options_dirty = true;
			s.options_resent++;
		}
		s.focus_ok        = true;
		s.focus_logged_fg = nullptr;
		return;
	}
	s.focus_ok = false;
	s.focus_lost++;
	static const bool fix  = !EnvIs("KYTY_DLSSG_FOCUS", "0");
	const bool        own  = WindowPid(fg) == GetCurrentProcessId();
	bool              done = false;
	if (fix && own) {
		HWND target = GetAncestor(s.hwnd, GA_ROOT);
		done        = SetForegroundWindow(target != nullptr ? target : s.hwnd) != FALSE;
		if (done) {
			s.focus_given++;
		}
	}
	if (fg != s.focus_logged_fg || now - s.focus_logged_at >= std::chrono::seconds(30)) {
		s.focus_logged_fg = fg;
		s.focus_logged_at = now;
		Say("sans le focus pour Streamline (DLSS-G se coupe) ; premier plan : %s%s ; %s", WindowText(fg).c_str(),
		    own ? (fix ? (done ? " -> premier plan rendu au jeu" : " -> SetForegroundWindow refuse") : " (KYTY_DLSSG_FOCUS=0)")
		        : " (autre application : rien fait)",
		    Lineage(s.hwnd).c_str());
	}
}

void PeriodicLog() {
	auto&      s   = S();
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last_log < std::chrono::seconds(10)) {
		return;
	}
	s.last_log = now;
	Say("battement 10 s : presentations par le mandataire SL %llu (erreurs %llu) ; slDLSSGSetOptions %llu appel(s) (dont "
	    "on %llu, dernier mode %s) ; slDLSSGGetState : etat %s (0x%x), images presentees par image du jeu derniere %u, "
	    "max %u, moyenne %.2f ; etiquettes acceptees %llu, refusees %llu ; images sans releve %llu, releve repris %llu ; "
	    "autres erreurs SL %llu (derniere : %s) ; focus perdu %llu controle(s), rendu %llu fois, options on renvoyees %llu",
	    static_cast<unsigned long long>(s.hb_presents), static_cast<unsigned long long>(s.hb_present_errors),
	    static_cast<unsigned long long>(s.hb_options), static_cast<unsigned long long>(s.hb_options_on),
	    s.last_mode_sent == sl::DLSSGMode::eOn ? "on" : "off", StatusText(s.last_status).c_str(), s.last_status,
	    s.last_frames_presented, s.hb_frames_max,
	    s.hb_presents != 0 ? static_cast<double>(s.hb_frames_sum) / static_cast<double>(s.hb_presents) : 0.0,
	    static_cast<unsigned long long>(s.hb_tags_ok), static_cast<unsigned long long>(s.hb_tags_bad),
	    static_cast<unsigned long long>(s.hb_no_inputs), static_cast<unsigned long long>(s.hb_reused),
	    static_cast<unsigned long long>(s.hb_sl_errors), s.last_error.empty() ? "aucune" : s.last_error.c_str(),
	    static_cast<unsigned long long>(s.focus_lost), static_cast<unsigned long long>(s.focus_given),
	    static_cast<unsigned long long>(s.options_resent));
	s.focus_lost = s.focus_given = s.options_resent = 0;
	Say("totaux : images generees %llu, presentees %llu | images du jeu %llu (generation %llu, coupee %llu), releves %llu, "
	    "etiquettes refusees %llu, VRAM DLSS-G ~%llu Mo",
	    static_cast<unsigned long long>(s.generated), static_cast<unsigned long long>(s.presented),
	    static_cast<unsigned long long>(s.game_frames), static_cast<unsigned long long>(s.frames_on),
	    static_cast<unsigned long long>(s.frames_off), static_cast<unsigned long long>(s.capture.Captures()),
	    static_cast<unsigned long long>(s.tag_failures), static_cast<unsigned long long>(s.last_vram >> 20u));
	s.hb_presents = s.hb_present_errors = s.hb_options = s.hb_options_on = 0;
	s.hb_tags_ok = s.hb_tags_bad = s.hb_no_inputs = s.hb_reused = s.hb_sl_errors = s.hb_frames_sum = 0;
	s.hb_frames_max = 0;
	s.last_error.clear();
}

} // namespace

bool Requested() {
	static const bool requested = EnvIs("KYTY_DLSSG", "1");
	return requested;
}

bool Loaded() {
	return S().loaded;
}

bool Active() {
	return S().active;
}

bool Initialize() {
	auto& s = S();
	if (!Requested()) {
		return false;
	}
	if (s.tried) {
		return s.loaded;
	}
	s.tried = true;
	if (EnvIs("KYTY_FSR3_FG", "1")) {
		Say("KYTY_FSR3_FG=1 ignore : DLSS-G prime sur FSR 3");
	}
	s.dir = Env("KYTY_DLSSG_DIR") != nullptr ? Widen(Env("KYTY_DLSSG_DIR")) : ExeDir() + L"dlssg";
	while (!s.dir.empty() && (s.dir.back() == L'\\' || s.dir.back() == L'/')) {
		s.dir.pop_back();
	}
	Say("runtime %s", Narrow(s.dir).c_str());
	{
		DWORD value = 0, size = sizeof(value);
		if (RegGetValueA(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", "HwSchMode",
		                 RRF_RT_REG_DWORD, nullptr, &value, &size) == ERROR_SUCCESS) {
			Say("planification GPU materielle (HAGS) : HwSchMode=%lu (2 = activee)", value);
		} else {
			Say("planification GPU materielle (HAGS) : valeur absente (defaut du pilote)");
		}
	}
	// 1. Le debloqueur avant Streamline (accord du porteur du 14/12).
	if (!EnvIs("KYTY_DLSSG_UNLOCKER", "0")) {
		const std::wstring path = s.dir + L"\\mfg\\MFGUnlocker.dll";
		HMODULE            m    = LoadLibraryW(path.c_str());
		Say("MFGUnlocker.dll %s (erreur %lu)", m != nullptr ? "charge" : "NON charge", m != nullptr ? 0ul : GetLastError());
	} else {
		Say("MFGUnlocker.dll non charge (KYTY_DLSSG_UNLOCKER=0)");
	}
	// 2. L'interposeur (ses dependances se trouvent dans son dossier).
	const std::wstring sl_dir = s.dir + L"\\streamline";
	SetDllDirectoryW(sl_dir.c_str());
	HMODULE interposer = LoadLibraryW((sl_dir + L"\\sl.interposer.dll").c_str());
	if (interposer == nullptr) {
		Say("sl.interposer.dll introuvable (%s, erreur %lu) : DLSS-G coupe", Narrow(sl_dir).c_str(), GetLastError());
		SetDllDirectoryW(nullptr);
		return false;
	}
	s.dll_loaded = true;
	bool ok      = Resolve(interposer, "slInit", s.sl_init) &&
	          Resolve(interposer, "slGetFeatureRequirements", s.sl_requirements) &&
	          Resolve(interposer, "slSetVulkanInfo", s.sl_vulkan_info) &&
	          Resolve(interposer, "slIsFeatureSupported", s.sl_supported) &&
	          Resolve(interposer, "slGetFeatureFunction", s.sl_function) &&
	          Resolve(interposer, "slGetNewFrameToken", s.sl_new_token) &&
	          Resolve(interposer, "slSetConstants", s.sl_constants) &&
	          Resolve(interposer, "slSetTagForFrame", s.sl_tag);
	s.gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(interposer, "vkGetDeviceProcAddr"));
	s.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(interposer, "vkGetInstanceProcAddr"));
	if (!ok || s.gdpa == nullptr || s.gipa == nullptr) {
		Say("interposeur incomplet : DLSS-G coupe");
		return false;
	}
	// 3. slInit : Vulkan, accroche manuelle, OTA coupe, journal dans _DLSSG a cote de l'executable.
	s.log_dir = ExeDir() + L"_DLSSG";
	CreateDirectoryW(s.log_dir.c_str(), nullptr);
	static std::wstring        plugin_sl, plugin_dlss;
	plugin_sl   = sl_dir;
	plugin_dlss = s.dir + L"\\dlss";
	static const wchar_t*      paths[2];
	paths[0] = plugin_sl.c_str();
	paths[1] = plugin_dlss.c_str();
	static const sl::Feature   features[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
	sl::Preferences            pref {};
	pref.showConsole        = false;
	pref.logLevel           = EnvIs("KYTY_DLSSG_SL_LOG", "verbose") ? sl::LogLevel::eVerbose : sl::LogLevel::eDefault;
	pref.pathsToPlugins     = paths;
	pref.numPathsToPlugins  = 2;
	pref.pathToLogsAndData  = s.log_dir.c_str();
	pref.logMessageCallback = SlLog;
	// eUseFrameBasedResourceTagging : obligatoire avec slSetTagForFrame (sinon chaque appel rend
	// eErrorInvalidIntegration, sl.cpp:387 ; essai du 14/12 : toutes les etiquettes refusees, DLSS-G jamais cree).
	pref.flags = sl::PreferenceFlags::eUseManualHooking | sl::PreferenceFlags::eDisableCLStateTracking |
	             sl::PreferenceFlags::eUseFrameBasedResourceTagging;
	pref.featuresToLoad     = features;
	pref.numFeaturesToLoad  = 3;
	pref.applicationId      = 0;
	pref.engine             = sl::EngineType::eCustom;
	pref.engineVersion      = kEngineVersion;
	pref.projectId          = kProjectId;
	pref.renderAPI          = sl::RenderAPI::eVulkan;
	const sl::Result r      = s.sl_init(pref, sl::kSDKVersion);
	Say("slInit(Vulkan, accroche manuelle, etiquetage par trame, DLSS-G + Reflex + PCL, OTA coupe, drapeaux 0x%llx) -> %s ; "
	    "journal %s\\sl.log",
	    static_cast<unsigned long long>(pref.flags), sl::getResultAsStr(r), Narrow(s.log_dir).c_str());
	if (r != sl::Result::eOk) {
		return false;
	}
	// 4. Exigences de chaque fonctionnalite.
	const auto add_unique = [](std::vector<std::string>& list, const char* value) {
		for (const auto& e: list) {
			if (e == value) {
				return;
			}
		}
		list.emplace_back(value);
	};
	for (const sl::Feature f: features) {
		sl::FeatureRequirements q {};
		const sl::Result        rq = s.sl_requirements(f, q);
		if (rq != sl::Result::eOk) {
			Say("slGetFeatureRequirements(%s) -> %s", sl::getFeatureAsStr(f), sl::getResultAsStr(rq));
			continue;
		}
		Say("%s : files graphique %u, calcul %u, flot optique %u ; vsync coupee exigee %s, HAGS exigee %s",
		    sl::getFeatureAsStr(f), q.vkNumGraphicsQueuesRequired, q.vkNumComputeQueuesRequired,
		    q.vkNumOpticalFlowQueuesRequired,
		    (static_cast<uint32_t>(q.flags) & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVSyncOffRequired)) != 0 ? "oui" : "non",
		    (static_cast<uint32_t>(q.flags) & static_cast<uint32_t>(sl::FeatureRequirementFlags::eHardwareSchedulingRequired)) != 0 ? "oui" : "non");
		for (uint32_t i = 0; i < q.vkNumInstanceExtensions; i++) {
			add_unique(s.req.instance_extensions, q.vkInstanceExtensions[i]);
		}
		for (uint32_t i = 0; i < q.vkNumDeviceExtensions; i++) {
			add_unique(s.req.device_extensions, q.vkDeviceExtensions[i]);
		}
		for (uint32_t i = 0; i < q.vkNumFeatures12; i++) {
			add_unique(s.req.features12, q.vkFeatures12[i]);
		}
		for (uint32_t i = 0; i < q.vkNumFeatures13; i++) {
			add_unique(s.req.features13, q.vkFeatures13[i]);
		}
		s.req.graphics_queues += q.vkNumGraphicsQueuesRequired;
		s.req.compute_queues += q.vkNumComputeQueuesRequired;
		s.req.optical_flow_queues += q.vkNumOpticalFlowQueuesRequired;
	}
	s.loaded = true;
	return true;
}

void AppendInstanceExtensions(std::vector<const char*>& required, const std::vector<vk::ExtensionProperties>& available) {
	auto& s = S();
	if (!s.loaded) {
		return;
	}
	for (const auto& e: s.req.instance_extensions) {
		if (Has(required, e.c_str())) {
			continue;
		}
		if (Has(available, e.c_str())) {
			required.push_back(e.c_str());
			Say("extension d'instance ajoutee : %s", e.c_str());
		} else {
			Say("extension d'instance ABSENTE : %s", e.c_str());
		}
	}
}

void AppendDeviceExtensions(std::vector<const char*>& extensions, const std::vector<vk::ExtensionProperties>& available) {
	auto& s = S();
	if (!s.loaded) {
		return;
	}
	for (const auto& e: s.req.device_extensions) {
		if (Has(extensions, e.c_str())) {
			continue;
		}
		if (Has(available, e.c_str())) {
			extensions.push_back(e.c_str());
		} else {
			Say("extension de peripherique ABSENTE : %s", e.c_str());
		}
	}
	Say("%zu extension(s) de peripherique exigee(s) par Streamline", s.req.device_extensions.size());
}

bool PlanQueues(vk::PhysicalDevice physical, uint32_t host_family, uint32_t host_count, uint32_t transfer_family,
                QueuePlan& plan) {
	auto& s = S();
	plan    = {};
	if (!s.loaded) {
		return false;
	}
	uint32_t count = 0;
	physical.getQueueFamilyProperties(&count, nullptr);
	std::vector<vk::QueueFamilyProperties> families(count);
	physical.getQueueFamilyProperties(&count, families.data());
	if (host_family >= count) {
		return false;
	}
	uint32_t used_host = host_count;
	// Graphique : a la suite des files de l'emulateur dans sa famille.
	plan.graphics_family = host_family;
	plan.graphics_index  = used_host;
	plan.graphics_count  = s.req.graphics_queues;
	used_host += plan.graphics_count;
	// Calcul : une famille de calcul sans graphique (autre que celle des copies DMA), sinon celle de l'emulateur.
	plan.compute_family = host_family;
	for (uint32_t f = 0; f < count; f++) {
		const auto flags = families[f].queueFlags;
		if (f != host_family && f != transfer_family && (flags & vk::QueueFlagBits::eCompute) &&
		    !(flags & vk::QueueFlagBits::eGraphics) && families[f].queueCount >= s.req.compute_queues) {
			plan.compute_family = f;
			break;
		}
	}
	plan.compute_count = s.req.compute_queues;
	if (plan.compute_family == host_family) {
		plan.compute_shared = true;
		plan.compute_index  = used_host;
		used_host += plan.compute_count;
	}
	if (used_host > families[host_family].queueCount) {
		Say("famille %u : %u files demandees pour %u disponibles, DLSS-G coupe", host_family, used_host,
		    families[host_family].queueCount);
		return false;
	}
	// Flot optique natif : premiere famille de flot optique sans graphique ni calcul, file 0.
	if (s.req.optical_flow_queues > 0) {
		for (uint32_t f = 0; f < count; f++) {
			const auto flags = families[f].queueFlags;
			if ((flags & vk::QueueFlagBits::eOpticalFlowNV) &&
			    !(flags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute)) && families[f].queueCount > 0) {
				plan.optical_flow        = true;
				plan.optical_flow_family = f;
				break;
			}
		}
	}
	Say("files : graphique famille %u index %u (+%u), calcul famille %u index %u (+%u), flot optique %s%u",
	    plan.graphics_family, plan.graphics_index, plan.graphics_count, plan.compute_family, plan.compute_index,
	    plan.compute_count, plan.optical_flow ? "natif famille " : "en interop ", plan.optical_flow_family);
	s.plan       = plan;
	s.plan_valid = true;
	return true;
}

void MergeFeatures(VkPhysicalDeviceVulkan12Features& features12, VkPhysicalDeviceVulkan13Features& features13) {
	auto& s = S();
	if (!s.loaded) {
		return;
	}
	std::vector<const char*> n12, n13;
	for (const auto& e: s.req.features12) {
		n12.push_back(e.c_str());
	}
	for (const auto& e: s.req.features13) {
		n13.push_back(e.c_str());
	}
	const auto add12 = sl::getVkPhysicalDeviceVulkan12Features(static_cast<uint32_t>(n12.size()), n12.data());
	const auto add13 = sl::getVkPhysicalDeviceVulkan13Features(static_cast<uint32_t>(n13.size()), n13.data());
	// Apres sType et pNext, ces structures ne contiennent que des VkBool32.
	const auto merge = [](auto& dst, const auto& src, size_t first_offset) {
		auto*        d = reinterpret_cast<VkBool32*>(reinterpret_cast<char*>(&dst) + first_offset);
		const auto*  a = reinterpret_cast<const VkBool32*>(reinterpret_cast<const char*>(&src) + first_offset);
		const size_t n = (sizeof(dst) - first_offset) / sizeof(VkBool32);
		for (size_t i = 0; i < n; i++) {
			d[i] = (d[i] != VK_FALSE || a[i] != VK_FALSE) ? VK_TRUE : VK_FALSE;
		}
	};
	merge(features12, add12, offsetof(VkPhysicalDeviceVulkan12Features, samplerMirrorClampToEdge));
	merge(features13, add13, offsetof(VkPhysicalDeviceVulkan13Features, robustImageAccess));
}

void SetVulkanInfo(GraphicContext& graphics) {
	auto& s = S();
	if (!s.loaded || !s.plan_valid) {
		if (s.loaded) {
			Say("files non prevues : DLSS-G coupe");
		}
		return;
	}
	sl::VulkanInfo vi {};
	vi.device                   = static_cast<VkDevice>(graphics.device);
	vi.instance                 = static_cast<VkInstance>(graphics.instance);
	vi.physicalDevice           = static_cast<VkPhysicalDevice>(graphics.physical_device);
	vi.graphicsQueueFamily      = s.plan.graphics_family;
	vi.graphicsQueueIndex       = s.plan.graphics_index;
	vi.computeQueueFamily       = s.plan.compute_family;
	vi.computeQueueIndex        = s.plan.compute_index;
	vi.useNativeOpticalFlowMode = s.plan.optical_flow;
	vi.opticalFlowQueueFamily   = s.plan.optical_flow ? s.plan.optical_flow_family : 0;
	vi.opticalFlowQueueIndex    = 0;
	sl::Result r                = s.sl_vulkan_info(vi);
	Say("slSetVulkanInfo(flot optique natif %s) -> %s", s.plan.optical_flow ? "oui" : "non", sl::getResultAsStr(r));
	if (r != sl::Result::eOk) {
		return;
	}
	sl::AdapterInfo adapter {};
	adapter.vkPhysicalDevice = static_cast<VkPhysicalDevice>(graphics.physical_device);
	r                        = s.sl_supported(sl::kFeatureDLSS_G, adapter);
	Say("slIsFeatureSupported(DLSS-G) -> %s", sl::getResultAsStr(r));
	if (r != sl::Result::eOk) {
		Say("DLSS-G non pris en charge : presentation normale (le debloqueur est-il charge ?)");
		return;
	}
	bool ok = FeatureFunction(sl::kFeatureDLSS_G, "slDLSSGSetOptions", s.sl_dlssg_options) &&
	          FeatureFunction(sl::kFeatureDLSS_G, "slDLSSGGetState", s.sl_dlssg_state);
	// Reflex et PCL : facultatifs pour l'appel, mais DLSS-G attend les marqueurs de presentation.
	FeatureFunction(sl::kFeatureReflex, "slReflexSetOptions", s.sl_reflex_options);
	FeatureFunction(sl::kFeatureReflex, "slReflexSleep", s.sl_reflex_sleep);
	FeatureFunction(sl::kFeaturePCL, "slPCLSetMarker", s.sl_marker);
	const VkDevice   device   = vi.device;
	const VkInstance instance = vi.instance;
	s.create_swapchain  = reinterpret_cast<PFN_vkCreateSwapchainKHR>(s.gdpa(device, "vkCreateSwapchainKHR"));
	s.destroy_swapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(s.gdpa(device, "vkDestroySwapchainKHR"));
	s.swapchain_images  = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(s.gdpa(device, "vkGetSwapchainImagesKHR"));
	s.acquire           = reinterpret_cast<PFN_vkAcquireNextImageKHR>(s.gdpa(device, "vkAcquireNextImageKHR"));
	s.present           = reinterpret_cast<PFN_vkQueuePresentKHR>(s.gdpa(device, "vkQueuePresentKHR"));
	s.device_wait_idle  = reinterpret_cast<PFN_vkDeviceWaitIdle>(s.gdpa(device, "vkDeviceWaitIdle"));
	s.create_surface    = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(s.gipa(instance, "vkCreateWin32SurfaceKHR"));
	s.destroy_surface   = reinterpret_cast<PFN_vkDestroySurfaceKHR>(s.gipa(instance, "vkDestroySurfaceKHR"));
	if (!ok || s.create_swapchain == nullptr || s.destroy_swapchain == nullptr || s.swapchain_images == nullptr ||
	    s.acquire == nullptr || s.present == nullptr) {
		Say("mandataires de la chaine introuvables : DLSS-G coupe");
		return;
	}
	if (s.sl_reflex_options != nullptr) {
		sl::ReflexOptions reflex {};
		reflex.mode                 = EnvIs("KYTY_DLSSG_REFLEX", "0") ? sl::ReflexMode::eOff : sl::ReflexMode::eLowLatency;
		reflex.useMarkersToOptimize = false;
		r                           = s.sl_reflex_options(reflex);
		Say("slReflexSetOptions(%s) -> %s ; slReflexSleep %s (KYTY_DLSSG_REFLEX_SLEEP)",
		    sl::getReflexModeAsStr(reflex.mode), sl::getResultAsStr(r),
		    EnvIs("KYTY_DLSSG_REFLEX_SLEEP", "1") ? "appele" : "non appele");
	}
	sl::DLSSGState state {};
	r = s.sl_dlssg_state(sl::ViewportHandle(0), state, nullptr);
	uint32_t wanted = 1;
	if (const char* v = Env("KYTY_DLSSG_FRAMES"); v != nullptr) {
		wanted = static_cast<uint32_t>(std::max(1L, std::strtol(v, nullptr, 10)));
	}
	if (r == sl::Result::eOk && state.numFramesToGenerateMax > 0) {
		wanted = std::min(wanted, state.numFramesToGenerateMax);
	}
	s.frames_to_generate = wanted;
	Say("slDLSSGGetState -> %s : %u image(s) generee(s) au plus, %u demandee(s) (KYTY_DLSSG_FRAMES), cote minimal %u",
	    sl::getResultAsStr(r), state.numFramesToGenerateMax, wanted, state.minWidthOrHeight);
	s.active = true;
	Say("actif : la chaine de presentation passe par Streamline");
}

bool CreateSurface(VkInstance instance, void* hinstance, void* hwnd, VkSurfaceKHR* surface) {
	auto& s = S();
	if (!s.active || s.create_surface == nullptr || hwnd == nullptr) {
		return false;
	}
	VkWin32SurfaceCreateInfoKHR info {};
	info.sType       = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
	info.hinstance   = static_cast<HINSTANCE>(hinstance);
	info.hwnd        = static_cast<HWND>(hwnd);
	const VkResult r = s.create_surface(instance, &info, nullptr, surface);
	if (r == VK_SUCCESS) {
		s.hwnd = static_cast<HWND>(hwnd);
	}
	Say("surface par le mandataire Streamline -> %d ; fenetre %s ; premier plan %s ; %s", static_cast<int>(r),
	    WindowText(static_cast<HWND>(hwnd)).c_str(), WindowText(GetForegroundWindow()).c_str(),
	    Lineage(static_cast<HWND>(hwnd)).c_str());
	return r == VK_SUCCESS;
}

bool DestroySurface(VkInstance instance, VkSurfaceKHR surface) {
	auto& s = S();
	if (!s.active || s.destroy_surface == nullptr) {
		return false;
	}
	s.destroy_surface(instance, surface, nullptr);
	return true;
}

VkResult CreateSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info, VkSwapchainKHR* swapchain) {
	const VkResult r = S().create_swapchain(device, info, nullptr, swapchain);
	Say("chaine de presentation par Streamline (%ux%u, mode %d) -> %d", info->imageExtent.width,
	    info->imageExtent.height, static_cast<int>(info->presentMode), static_cast<int>(r));
	return r;
}

void DestroySwapchain(VkDevice device, VkSwapchainKHR swapchain) {
	S().destroy_swapchain(device, swapchain, nullptr);
}

VkResult GetSwapchainImages(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count, VkImage* images) {
	return S().swapchain_images(device, swapchain, count, images);
}

VkResult AcquireNextImage(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore,
                          VkFence fence, uint32_t* index) {
	return S().acquire(device, swapchain, timeout, semaphore, fence, index);
}

bool PresentHoldsQueueLock() {
	static const bool hold = !EnvIs("KYTY_DLSSG_PRESENT_LOCK", "0");
	return hold;
}

VkResult QueuePresent(VkQueue queue, const VkPresentInfoKHR* info) {
	auto& s = S();
	if (s.token == nullptr || s.token_used) {
		// Presentation sans PrepareFrame (ne devrait pas arriver) : un jeton a part, pour que les marqueurs suivent.
		s.frame_index++;
		s.sl_new_token(s.token, &s.frame_index);
	}
	s.token_used = true;
	Marker(sl::PCLMarker::eRenderSubmitEnd);
	Marker(sl::PCLMarker::ePresentStart);
	const VkResult result = s.present(queue, info);
	Marker(sl::PCLMarker::ePresentEnd);
	s.hb_presents++;
	if (result != VK_SUCCESS) {
		s.hb_present_errors++;
	}
	sl::DLSSGState   state {};
	const sl::Result rs = s.sl_dlssg_state(sl::ViewportHandle(0), state, nullptr);
	if (rs != sl::Result::eOk) {
		NoteSlError("slDLSSGGetState", rs);
	} else {
		s.last_frames_presented = state.numFramesActuallyPresented;
		s.hb_frames_sum += state.numFramesActuallyPresented;
		s.hb_frames_max = std::max(s.hb_frames_max, state.numFramesActuallyPresented);
		s.presented += state.numFramesActuallyPresented;
		if (state.numFramesActuallyPresented > 1) {
			s.generated += state.numFramesActuallyPresented - 1;
		}
		s.last_status = static_cast<uint32_t>(state.status);
		s.last_vram   = state.estimatedVRAMUsageInBytes;
	}
	PeriodicLog();
	return result;
}

void OnSwapchainCreated(GraphicContext& graphics, VkExtent2D extent, uint32_t image_count) {
	auto& s = S();
	if (!s.active) {
		return;
	}
	s.extent            = extent;
	s.image_count       = image_count;
	s.options_dirty     = true;
	s.prev_camera_valid = false;
	s.capture.Start(&graphics, extent);
}

void OnSwapchainDestroyed(GraphicContext& graphics) {
	auto& s = S();
	if (!s.active) {
		return;
	}
	// vkDeviceWaitIdle fait partie des crochets obligatoires (sl_hooks.h) : DLSS-G y vide ses files de presentation
	// avant que la chaine et les copies ne disparaissent.
	if (s.device_wait_idle != nullptr) {
		const VkResult r = s.device_wait_idle(static_cast<VkDevice>(graphics.device));
		if (r != VK_SUCCESS) {
			Say("vkDeviceWaitIdle (mandataire) -> %d", static_cast<int>(r));
		}
	}
	s.capture.Stop(static_cast<VkDevice>(graphics.device));
	s.prev_camera_valid = false;
	s.last_frame_valid  = false;
	s.missing           = 0;
}

void PrepareFrame(VkCommandBuffer command) {
	auto& s = S();
	if (!s.active) {
		return;
	}
	s.frame_index++;
	if (const sl::Result rt = s.sl_new_token(s.token, &s.frame_index); rt != sl::Result::eOk || s.token == nullptr) {
		NoteSlError("slGetNewFrameToken", rt);
		s.token = nullptr;
		return;
	}
	s.token_used = false;
	static const bool sleep = EnvIs("KYTY_DLSSG_REFLEX_SLEEP", "1");
	if (sleep && s.sl_reflex_sleep != nullptr) {
		s.sl_reflex_sleep(*s.token);
	}
	// L'emulateur n'a pas de boucle de simulation a lui : les marqueurs encadrent la presentation.
	Marker(sl::PCLMarker::eSimulationStart);
	Marker(sl::PCLMarker::eSimulationEnd);
	Marker(sl::PCLMarker::eRenderSubmitStart);

	static const uint64_t warmup = [] {
		const char* v = Env("KYTY_DLSSG_WARMUP");
		return v != nullptr ? std::strtoull(v, nullptr, 10) : uint64_t {0};
	}();
	// Tolerance : jusqu'a `grace` images de suite sans releve frais, la generation reste en marche sur le dernier
	// releve (memes copies, camera inchangee) au lieu de basculer off/on a chaque image (chaque bascule remet
	// DLSS-G a zero). Au-dela, generation coupee. KYTY_DLSSG_GRACE=<n> (defaut 8).
	static const uint32_t grace = [] {
		const char* v = Env("KYTY_DLSSG_GRACE");
		return v != nullptr ? static_cast<uint32_t>(std::strtoul(v, nullptr, 10)) : 8u;
	}();
	s.game_frames++;
	FrameGenInputs::Frame frame;
	bool                  fresh  = s.capture.Take(frame, 2) && s.game_frames > warmup;
	bool                  reused = false;
	if (fresh) {
		s.last_frame       = frame;
		s.last_frame_valid = true;
		s.missing          = 0;
	} else if (s.was_on && s.last_frame_valid && s.missing < grace) {
		s.missing++;
		frame  = s.last_frame;
		reused = true;
		s.hb_reused++;
	} else {
		s.missing++;
		s.hb_no_inputs++;
	}
	const bool have = fresh || reused;

	sl::Constants constants {};
	const bool    reset = !have || !s.was_on;
	FillConstants(constants, have ? &frame : nullptr, reset);
	if (const sl::Result rc = s.sl_constants(constants, *s.token, sl::ViewportHandle(0)); rc != sl::Result::eOk) {
		NoteSlError("slSetConstants", rc);
	}
	if (have && frame.camera) {
		std::memcpy(s.prev_cam, frame.cam, sizeof(s.prev_cam));
		s.prev_camera_valid = true;
	} else if (!have) {
		s.prev_camera_valid = false;
	}

	bool on = false;
	if (have) {
		// Copies du releve (R32F et vecteurs), en lecture ; Streamline en fait ses propres copies dans `command`.
		const auto& depth  = s.capture.Depth();
		const auto& motion = s.capture.Motion();
		sl::Resource depth_res(sl::ResourceType::eTex2d, reinterpret_cast<void*>(depth.image),
		                       reinterpret_cast<void*>(depth.memory), reinterpret_cast<void*>(depth.view),
		                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		depth_res.width        = depth.info.extent.width;
		depth_res.height       = depth.info.extent.height;
		depth_res.nativeFormat = depth.info.format;
		depth_res.mipLevels    = 1;
		depth_res.arrayLayers  = 1;
		depth_res.flags        = 0;
		depth_res.usage        = depth.info.usage;
		sl::Resource motion_res(sl::ResourceType::eTex2d, reinterpret_cast<void*>(motion.image),
		                        reinterpret_cast<void*>(motion.memory), reinterpret_cast<void*>(motion.view),
		                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		motion_res.width        = motion.info.extent.width;
		motion_res.height       = motion.info.extent.height;
		motion_res.nativeFormat = motion.info.format;
		motion_res.mipLevels    = 1;
		motion_res.arrayLayers  = 1;
		motion_res.flags        = 0;
		motion_res.usage        = motion.info.usage;
		const sl::Extent extent {0, 0, frame.width, frame.height};
		// Image affichee : ressource nulle permise (Streamline connait l'image presentee), seule la zone compte
		// (sinon « Invalid backbuffer resource extent (0 x 0) », dlfgPresent.cpp:421).
		const sl::Extent back_extent {0, 0, s.extent.width, s.extent.height};
		sl::ResourceTag  tags[] = {
            sl::ResourceTag(&depth_res, sl::kBufferTypeDepth, sl::ResourceLifecycle::eOnlyValidNow, &extent),
            sl::ResourceTag(&motion_res, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eOnlyValidNow, &extent),
            sl::ResourceTag(nullptr, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, &back_extent),
        };
		const sl::Result r = s.sl_tag(*s.token, sl::ViewportHandle(0), tags, 3,
		                              reinterpret_cast<sl::CommandBuffer*>(command));
		if (r == sl::Result::eOk) {
			on = true;
			s.hb_tags_ok++;
		} else {
			s.tag_failures++;
			s.hb_tags_bad++;
			s.last_error = std::string("slSetTagForFrame -> ") + sl::getResultAsStr(r);
			static int logged = 0;
			if (logged++ < 16) {
				Say("slSetTagForFrame -> %s : generation coupee pour cette image", sl::getResultAsStr(r));
			}
		}
	}
	if (!have && s.extent.width != 0) {
		// Sans entrees : la zone de l'image affichee quand meme (evite « Invalid backbuffer resource extent 0 x 0 »).
		const sl::Extent back_extent {0, 0, s.extent.width, s.extent.height};
		sl::ResourceTag  back(nullptr, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, &back_extent);
		if (const sl::Result rb = s.sl_tag(*s.token, sl::ViewportHandle(0), &back, 1,
		                                   reinterpret_cast<sl::CommandBuffer*>(command));
		    rb != sl::Result::eOk) {
			NoteSlError("slSetTagForFrame(image affichee)", rb);
		}
	}
	if (on) {
		ForceForegroundOnce();
		CheckFocus();
		// Mode on mais toujours 1 image presentee par image du jeu depuis 5 s : options renvoyees (au plus toutes les
		// 5 s), pour que Streamline reevalue.
		const auto now = std::chrono::steady_clock::now();
		if (s.mode_sent != sl::DLSSGMode::eOn || s.last_frames_presented > 1) {
			s.one_since = now;
		} else if (now - s.one_since >= std::chrono::seconds(5)) {
			s.one_since     = now;
			s.options_dirty = true;
			s.options_resent++;
		}
	}
	SendOptions(on ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff);
	(on ? s.frames_on : s.frames_off)++;
	s.was_on = on;
}

void TerminateAfterShutdown() {
	auto& s = S();
	if (!s.dll_loaded) {
		return;
	}
	static std::atomic<bool> once {false};
	if (once.exchange(true)) {
		return;
	}
	std::printf("DLSS-G : sortie par TerminateProcess apres l'arret d'urgence (Streamline charge)\n");
	std::fflush(stdout);
	Common::Subsystems::EmergencyShutdownActive();
	Log::Flush();
	std::fflush(nullptr);
	TerminateProcess(GetCurrentProcess(), 0);
}

} // namespace Libs::Graphics::Dlssg
