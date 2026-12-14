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

#include <cstdint>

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

} // namespace Libs::Graphics::DlssSr

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_DLSSSUPERRES_H_
