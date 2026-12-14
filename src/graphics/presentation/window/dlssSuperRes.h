#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSSUPERRES_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSSUPERRES_H_

// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0).
// SDK NGX : licence NVIDIA (en-tetes et bibliotheque lus hors du depot, References\Streamline\external\ngx-sdk ;
// rien n'en est copie ici). Aucun code de vodka (GPL-3.0).
//
// 14/12/2026 (essai) : DLSS Super Resolution a la place de la passe d'agrandissement temporel du jeu (pixel shader
// 0x2936e5eca99d75e7, voir docs\conception-dlss-qualite-14-12.md). Coupe par defaut : sans KYTY_DLSS_SR, rien ne
// change (aucune extension, aucun journal, aucun dessin saute).
//
// Variables d'environnement :
//   KYTY_DLSS_SR=releve   etape 0 : a la passe du jeu, journal (une fois par seconde) des textures lues, des cibles
//                         ecrites, de la profondeur appariee et des constantes CB0 ; aucun changement d'image.
//   KYTY_DLSS_SR=dlaa     DLSS (NGX Vulkan) en mode DLAA a la taille de rendu de CB0 ; le dessin du jeu est saute.
//   KYTY_DLSS_SR=on       idem, qualite choisie d'apres le rapport rendu/sortie (100 % : DLAA ; 77 % : Ultra qualite).
//   KYTY_DLSS_SR_PRESET=K       preregle de rendu (lettre A..O, defaut K ; si la creation echoue en K : J).
//   KYTY_DLSS_SR_AUTOEXPOSURE=0 exposition fixe 1,0 (defaut : exposition automatique de DLSS).
//   KYTY_DLSS_SR_HISTORY=0      n'ecrit pas le resultat dans la 2e cible de la passe (defaut : si meme format et taille).
//   KYTY_DLSS_SR_COLOR=<i>      indice de la texture couleur d'entree (defaut : choix automatique, journalise).
//   KYTY_DLSS_SR_JITTER_SIGN, KYTY_DLSS_SR_MVEC_SIGN, KYTY_DLSS_SR_DEPTH_INVERTED, KYTY_DLSS_SR_MVEC_JITTERED :
//                               reglages des entrees ; a defaut ceux de DLSS-G (KYTY_DLSSG_*), sinon ceux valides
//                               pour FSR 3 (jitter +1, vecteurs -1, profondeur non inversee, vecteurs avec jitter).
//   KYTY_DLSS_SR_DIR=<dossier>  dossier de nvngx_dlss.dll (defaut : <KYTY_DLSSG_DIR ou dlssg\>\dlss).
//   KYTY_DLSS_SR_NGX_LOG=verbose journal NGX detaille (defaut : normal), dans le meme fichier.
// Repli sur : entree absente, usage de copie manquant, format de profondeur autre que D32, echec NGX -> le dessin
// du jeu est fait normalement (journalise, compte).

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <vector>

namespace Libs::Graphics {
struct GraphicContext;
} // namespace Libs::Graphics

namespace Libs::Graphics::DlssSr {

enum class Mode : uint8_t { Off, Releve, Dlaa, On };

// Lu une fois (KYTY_DLSS_SR).
[[nodiscard]] Mode GetMode();

// Journal fichier <dossier de l'executable>\_DLSS\dlss-sr.log (ajout, en-tete par session), pas la console.
void Log(const char* fmt, ...);
// Vrai au plus une fois par seconde (releve periodique).
[[nodiscard]] bool LogDue();
// Nom court d'un VkFormat courant (sinon son numero).
[[nodiscard]] const char* FormatName(uint32_t vk_format, char (&buffer)[24]);

// Modes dlaa / on : extensions d'instance et de peripherique exigees par NGX (si disponibles et absentes).
void AppendInstanceExtensions(std::vector<const char*>& required, const std::vector<vk::ExtensionProperties>& available);
void AppendDeviceExtensions(std::vector<const char*>& extensions, const std::vector<vk::ExtensionProperties>& available);

// Image du jeu : niveau `mip`, couche `layer` ; `width` x `height` = taille de ce niveau.
struct GameImage {
	VkImage  image  = VK_NULL_HANDLE;
	VkFormat format = VK_FORMAT_UNDEFINED;
	uint32_t width  = 0;
	uint32_t height = 0;
	uint32_t usage  = 0;
	uint32_t mip    = 0;
	uint32_t layer  = 0;
};

struct Inputs {
	// En VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL a l'appel, laissees ainsi.
	GameImage color;
	GameImage depth;
	GameImage motion;
	// En VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL a l'appel, laissees ainsi. history.image nul : pas de 2e cible.
	GameImage output;
	GameImage history;
	float     jitter_uv[2] {}; // CB0 mots 0-1 (UV, brut)
	uint32_t  width  = 0;      // taille de rendu (CB0 mots 6-7)
	uint32_t  height = 0;
};

// Raison du refus (nul : utilisable), avant toute commande. Ne touche a rien.
[[nodiscard]] const char* Refuse(const Inputs& in);
// DLSS dans `cmd` (tampon du jeu, fil de rendu) : copies des entrees, evaluation NGX, copie du resultat dans la (les)
// cible(s). Vrai : sortie ecrite, le dessin du jeu peut etre saute. Faux : rien d'ecrit (repli journalise).
bool Evaluate(GraphicContext& graphics, VkCommandBuffer cmd, const Inputs& in);
// Repli decide par l'appelant (journal limite, compte).
void NoteFallback(const char* why);

} // namespace Libs::Graphics::DlssSr

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSSUPERRES_H_
