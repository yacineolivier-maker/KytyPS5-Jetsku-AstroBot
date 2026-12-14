#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSGFRAMEGEN_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSGFRAMEGEN_H_

// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0).
// En-tetes Streamline (MIT, NVIDIA) copies dans 3rdparty_local/streamline (version 2.14.16).
// Idees tirees de vodka (GPL-3.0, integration D3D12 de DLSS-G d'une autre session), aucun code repris.
//
// 14/12/2026 (essai) : generation d'images DLSS (DLSS-G 2x) par NVIDIA Streamline en Vulkan, accroche manuelle
// (« manual hooking »). Coupee par defaut : sans KYTY_DLSSG=1, aucune DLL n'est chargee et l'instance, le
// peripherique et la chaine de presentation sont exactement ceux d'avant.
//
// Variables d'environnement :
//   KYTY_DLSSG=1               active (prime sur KYTY_FSR3_FG, journalise).
//   KYTY_DLSSG_DIR=<dossier>   runtime (streamline\, mfg\, dlss\) ; defaut : dlssg\ a cote de l'executable.
//   KYTY_DLSSG_UNLOCKER=0      ne charge pas mfg\MFGUnlocker.dll (DLSS-G refuse alors la RTX 30).
//   KYTY_DLSSG_FRAMES=<n>      images generees par image du jeu (defaut 1 = 2x).
//   KYTY_DLSSG_WARMUP=<n>      images du jeu avant d'activer la generation (defaut 0).
//   KYTY_DLSSG_REFLEX=0        Reflex basse latence coupe (defaut : eLowLatency).
//   KYTY_DLSSG_REFLEX_SLEEP=1  appelle slReflexSleep a chaque image (defaut : non).
//   KYTY_DLSSG_PRESENT_LOCK=0  la presentation Streamline ne prend pas queue_mutex (defaut : elle le prend).
//   KYTY_DLSSG_JITTER_SIGN=-1, KYTY_DLSSG_MVEC_SIGN=1, KYTY_DLSSG_DEPTH_INVERTED=1, KYTY_DLSSG_MVEC_JITTERED=0 :
//                              reglages des entrees (defauts : ceux valides pour FSR 3 le 30/11).
//   KYTY_DLSSG_SL_LOG=verbose  journal Streamline detaille (fichier _DLSSG\sl.log a cote de l'executable).
//   KYTY_DLSSG_GRACE=<n>       images de suite sans releve frais ou la generation reste en marche sur le dernier
//                              releve (defaut 8) ; au-dela elle est coupee.
//   KYTY_DLSSG_FOCUS=0         ne rend pas le premier plan a la fenetre du jeu (DLSS-G se coupe sans focus) ;
//                              par defaut il est rendu seulement s'il est pris par une fenetre de ce processus.
//   KYTY_DLSSG_FOCUS_START=0   ne donne pas le premier plan a la fenetre du jeu au debut de la generation (defaut :
//                              une fois, astuce Alt + AttachThreadInput, sauf fenetre ancree dans un autre processus).
// Journal : les lignes « DLSS-G : » vont aussi dans _DLSSG\dlssg.log a cote de l'executable (ajout, en-tete par
// session), avec un battement toutes les 10 s (presentations par le mandataire, slDLSSGSetOptions, etat
// slDLSSGGetState, etiquettes acceptees/refusees, erreurs Streamline).

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <vector>

namespace Libs::Graphics {
struct GraphicContext;
} // namespace Libs::Graphics

namespace Libs::Graphics::Dlssg {

// KYTY_DLSSG=1.
[[nodiscard]] bool Requested();
// Avant toute creation Vulkan (avant la fenetre SDL) : MFGUnlocker, sl.interposer, slInit. Vrai si slInit a reussi.
bool Initialize();
// slInit a reussi : les ajouts d'instance et de peripherique s'appliquent.
[[nodiscard]] bool Loaded();
// slSetVulkanInfo a reussi et DLSS-G est pris en charge : la chaine passe par Streamline.
[[nodiscard]] bool Active();

// Instance : extensions exigees par les fonctionnalites chargees (si disponibles et absentes).
void AppendInstanceExtensions(std::vector<const char*>& required, const std::vector<vk::ExtensionProperties>& available);
// Peripherique : extensions exigees (si disponibles et absentes).
void AppendDeviceExtensions(std::vector<const char*>& extensions, const std::vector<vk::ExtensionProperties>& available);

// Files supplementaires de Streamline, prevues a la creation du peripherique.
struct QueuePlan {
	uint32_t graphics_family = 0;
	uint32_t graphics_index  = 0;
	uint32_t graphics_count  = 0; // files graphiques ajoutees a la famille de l'emulateur
	uint32_t compute_family  = 0;
	uint32_t compute_index   = 0;
	uint32_t compute_count   = 0; // files de calcul (famille a part, ou ajoutees a celle de l'emulateur)
	bool     compute_shared  = false;
	bool     optical_flow    = false; // flot optique natif (famille dediee, file 0)
	uint32_t optical_flow_family = 0;
};
// `host_family`/`host_count` : famille et nombre de files de l'emulateur dans cette famille (avant les ajouts).
// Ne touche a rien et rend faux si Streamline n'est pas charge.
bool PlanQueues(vk::PhysicalDevice physical, uint32_t host_family, uint32_t host_count, uint32_t transfer_family,
                QueuePlan& plan);
// Fonctions Vulkan 1.2 / 1.3 exigees, ajoutees (OU) a celles de l'emulateur.
void MergeFeatures(VkPhysicalDeviceVulkan12Features& features12, VkPhysicalDeviceVulkan13Features& features13);
// Apres la creation du peripherique : slSetVulkanInfo, prise en charge, Reflex, fonctions de la chaine.
void SetVulkanInfo(GraphicContext& graphics);

// Surface par le mandataire de Streamline (correspondance surface -> fenetre). Faux : l'appelant garde la sienne.
bool CreateSurface(VkInstance instance, void* hinstance, void* hwnd, VkSurfaceKHR* surface);
bool DestroySurface(VkInstance instance, VkSurfaceKHR surface);

// Chaine de presentation par les mandataires de Streamline (Active() seulement).
VkResult CreateSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info, VkSwapchainKHR* swapchain);
void     DestroySwapchain(VkDevice device, VkSwapchainKHR swapchain);
VkResult GetSwapchainImages(VkDevice device, VkSwapchainKHR swapchain, uint32_t* count, VkImage* images);
VkResult AcquireNextImage(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore,
                          VkFence fence, uint32_t* index);
// Present Streamline (marqueurs de fin de soumission et de presentation autour).
VkResult QueuePresent(VkQueue queue, const VkPresentInfoKHR* info);
// La presentation doit-elle tenir queue_mutex (KYTY_DLSSG_PRESENT_LOCK, defaut oui).
[[nodiscard]] bool PresentHoldsQueueLock();

// Chaine creee (taille d'affichage et nombre d'images connus) : le releve des entrees du jeu commence.
void OnSwapchainCreated(GraphicContext& graphics, VkExtent2D extent, uint32_t image_count);
void OnSwapchainDestroyed(GraphicContext& graphics);

// Image du jeu prete : jeton de trame, marqueurs, constantes, etiquettes (copies valides maintenant, enregistrees
// dans `command`, le tampon de la presentation) et options. A appeler juste avant la fin de ce tampon.
void PrepareFrame(VkCommandBuffer command);

// Gestionnaire de sortie (atexit / at_quick_exit) : si Streamline est charge, vide l'etat d'urgence (sauvegardes,
// journaux) puis TerminateProcess, pour eviter la decharge des DLL (plantage, processus fantome gardant la VRAM).
void TerminateAfterShutdown();

} // namespace Libs::Graphics::Dlssg

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSGFRAMEGEN_H_
