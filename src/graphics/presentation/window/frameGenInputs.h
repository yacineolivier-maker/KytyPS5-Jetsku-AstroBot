#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_FRAMEGENINPUTS_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_FRAMEGENINPUTS_H_

// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0).
//
// 14/12/2026 : releve des entrees du jeu pour la generation d'images, commun a FSR 3 (fsr3FrameGen) et a DLSS-G
// (dlssgFrameGen). Extrait sans changement de comportement de fsr3FrameGen.cpp (piste c du 30/11) : profondeur du
// jeu (D32 / D32S8) recopiee en R32F par un tampon intermediaire, vecteurs de mouvement copies tels quels (UV, du
// precedent vers le courant), decalage d'image (UV), taille de rendu et camera (projection puis vue, vecteurs
// lignes). Un seul consommateur a la fois (les deux generations d'images sont exclusives).

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <mutex>

namespace Libs::Graphics {
struct GraphicContext;
} // namespace Libs::Graphics

namespace Libs::Graphics::FrameGenInputs {

// Image du jeu au moment du releve : en VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL a l'appel, laissee ainsi.
struct GameImage {
	VkImage  image  = VK_NULL_HANDLE;
	VkFormat format = VK_FORMAT_UNDEFINED;
	uint32_t width  = 0;
	uint32_t height = 0;
	uint32_t usage  = 0;
};

// Image creee par le releve (copie des entrees), laissee en VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.
struct Image {
	VkImage           image  = VK_NULL_HANDLE;
	VkDeviceMemory    memory = VK_NULL_HANDLE;
	VkImageView       view   = VK_NULL_HANDLE; // seulement si demande (DLSS-G)
	VkImageCreateInfo info {};
};

// Un releve : taille de rendu, decalage d'image en UV (brut, sans signe applique), camera.
struct Frame {
	bool     valid  = false;
	uint32_t width  = 0;
	uint32_t height = 0;
	float    jitter_uv[2] {};
	bool     camera = false;
	float    cam[32] {}; // projection puis vue (lignes, vecteurs lignes)
};

class Capture {
public:
	// `name` prefixe les messages (« FSR 3 », « DLSS-G ») ; `extra_usage` s'ajoute aux usages des copies ;
	// `views` cree une vue par copie.
	Capture(const char* name, VkImageUsageFlags extra_usage, bool views): m_name(name), m_extra_usage(extra_usage), m_views(views) {}

	// La presentation est prete (taille d'affichage connue) : les releves sont acceptes et ce releve devient celui
	// que lit le crochet du rendu (Current()).
	void Start(GraphicContext* graphics, VkExtent2D extent);
	// Plus aucun releve ne commence ; les copies sont detruites.
	void Stop(VkDevice device);
	[[nodiscard]] bool Accepting() const { return m_active && !m_failed; }

	void NoteCamera(const float* projection_then_view);
	// Copie profondeur (en R32F) et vecteurs dans les images du releve, dans le tampon de commandes du jeu (fil de
	// rendu).
	void Record(VkCommandBuffer command, const GameImage& depth, const GameImage& motion, const float jitter_uv[2],
	            uint32_t width, uint32_t height);

	// Presentation : le releve en attente devient le releve utilise. Vrai si les copies existent et si le releve
	// utilise a au plus `max_stale` presentations ; `out` recoit alors ce releve.
	bool Take(Frame& out, uint32_t max_stale);
	[[nodiscard]] const Image& Depth() const { return m_depth; }
	[[nodiscard]] const Image& Motion() const { return m_motion; }
	[[nodiscard]] uint64_t Captures() const { return m_captures; }

private:
	const char*       m_name;
	VkImageUsageFlags m_extra_usage;
	bool              m_views;
	GraphicContext*   m_graphics = nullptr;
	VkExtent2D        m_extent {};
	bool              m_active   = false;
	bool              m_failed   = false;
	bool              m_ready    = false;
	Image             m_depth;  // R32F
	Image             m_motion; // format des vecteurs du jeu
	VkBuffer          m_staging     = VK_NULL_HANDLE;
	VkDeviceMemory    m_staging_mem = VK_NULL_HANDLE;
	std::mutex        m_mutex; // releves (fil de rendu) / consommation (fil de presentation)
	float             m_camera[32] {};
	bool              m_camera_valid = false;
	Frame             m_pending;
	Frame             m_used;
	uint32_t          m_stale    = 99;
	uint64_t          m_captures = 0;
	bool              m_said_size = false, m_said_format = false, m_said_usage = false, m_said_motion = false;
};

// Le releve actif (nul : aucun) ; lu par le crochet du rendu a chaque dessin.
[[nodiscard]] Capture* Current();

// Outils Vulkan partages (memoire locale au GPU).
uint32_t FindMemoryType(const GraphicContext& g, uint32_t bits, VkMemoryPropertyFlags flags);
bool     CreateImage(GraphicContext& g, Image& n, VkFormat format, VkExtent2D extent, VkImageUsageFlags extra_usage,
                     bool view);
void     DestroyImage(VkDevice device, Image& n);

} // namespace Libs::Graphics::FrameGenInputs

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_FRAMEGENINPUTS_H_
