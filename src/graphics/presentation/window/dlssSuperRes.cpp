// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0).
// SDK NGX : licence NVIDIA (hors du depot). Aucun code de vodka (GPL-3.0). Voir dlssSuperRes.h.

#include "graphics/presentation/window/dlssSuperRes.h"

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
#include <mutex>
#include <string>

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

} // namespace Libs::Graphics::DlssSr
