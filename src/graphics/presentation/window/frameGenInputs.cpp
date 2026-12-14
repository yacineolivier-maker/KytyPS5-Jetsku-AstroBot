// Astro Bot PC — portage KytyPS5 (licence du projet : GPL-2.0). Voir frameGenInputs.h.
// Code deplace de fsr3FrameGen.cpp (30/11, piste c), comportement inchange pour FSR 3.

#include "graphics/presentation/window/frameGenInputs.h"

#include "graphics/host_gpu/graphicContext.h"

#include <atomic>
#include <cstdio>
#include <cstring>

namespace Libs::Graphics::FrameGenInputs {

namespace {

std::atomic<Capture*> g_current {nullptr};

// Barriere d'image (releve des entrees). Premiere et seconde portees larges (ALL_COMMANDS) : le releve est rare (une
// fois par image) et doit s'ordonner avec ce que le jeu et la generation d'images font de ces images avant et apres.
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

} // namespace

Capture* Current() {
	return g_current.load(std::memory_order_relaxed);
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

bool CreateImage(GraphicContext& g, Image& n, VkFormat format, VkExtent2D extent, VkImageUsageFlags extra_usage,
                 bool view) {
	const auto& d        = VULKAN_HPP_DEFAULT_DISPATCHER;
	n.info               = {};
	n.info.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	n.info.imageType     = VK_IMAGE_TYPE_2D;
	n.info.format        = format;
	n.info.extent        = {extent.width, extent.height, 1};
	n.info.mipLevels     = 1;
	n.info.arrayLayers   = 1;
	n.info.samples       = VK_SAMPLE_COUNT_1_BIT;
	n.info.tiling        = VK_IMAGE_TILING_OPTIMAL;
	n.info.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
	                       extra_usage;
	n.info.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
	n.info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	const VkDevice device = static_cast<VkDevice>(g.device);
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
	if (d.vkBindImageMemory(device, n.image, n.memory, 0) != VK_SUCCESS) {
		return false;
	}
	if (view) {
		VkImageViewCreateInfo v {};
		v.sType                       = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		v.image                       = n.image;
		v.viewType                    = VK_IMAGE_VIEW_TYPE_2D;
		v.format                      = format;
		v.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		v.subresourceRange.levelCount = 1;
		v.subresourceRange.layerCount = 1;
		if (d.vkCreateImageView(device, &v, nullptr, &n.view) != VK_SUCCESS) {
			return false;
		}
	}
	return true;
}

void DestroyImage(VkDevice device, Image& n) {
	const auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	if (n.view != VK_NULL_HANDLE) {
		d.vkDestroyImageView(device, n.view, nullptr);
	}
	if (n.image != VK_NULL_HANDLE) {
		d.vkDestroyImage(device, n.image, nullptr);
	}
	if (n.memory != VK_NULL_HANDLE) {
		d.vkFreeMemory(device, n.memory, nullptr);
	}
	n = {};
}

void Capture::Start(GraphicContext* graphics, VkExtent2D extent) {
	{
		std::scoped_lock lock(m_mutex);
		m_graphics = graphics;
		m_extent   = extent;
		m_active   = true;
	}
	g_current.store(this, std::memory_order_relaxed);
}

void Capture::Stop(VkDevice device) {
	Capture* self = this;
	g_current.compare_exchange_strong(self, nullptr);
	std::scoped_lock lock(m_mutex);
	m_active = false; // plus aucun releve ne commence
	DestroyImage(device, m_depth);
	DestroyImage(device, m_motion);
	if (m_staging != VK_NULL_HANDLE) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyBuffer(device, m_staging, nullptr);
	}
	if (m_staging_mem != VK_NULL_HANDLE) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(device, m_staging_mem, nullptr);
	}
	m_staging     = VK_NULL_HANDLE;
	m_staging_mem = VK_NULL_HANDLE;
	m_ready       = false;
	m_pending     = {};
	m_used        = {};
	m_stale       = 99;
}

void Capture::NoteCamera(const float* projection_then_view) {
	std::scoped_lock lock(m_mutex);
	std::memcpy(m_camera, projection_then_view, sizeof(m_camera));
	m_camera_valid = true;
}

namespace {
void OnceNote(const char* name, bool& done, const char* text) {
	if (!done) {
		done = true;
		std::printf("%s : %s\n", name, text);
		std::fflush(stdout);
	}
}
} // namespace

void Capture::Record(VkCommandBuffer cmd, const GameImage& depth, const GameImage& motion, const float jitter_uv[2],
                     uint32_t width, uint32_t height) {
	if (!Accepting()) {
		return;
	}
	if (width == 0 || height == 0 || width > m_extent.width || height > m_extent.height || depth.width < width ||
	    depth.height < height || motion.width < width || motion.height < height) {
		OnceNote(m_name, m_said_size, "releve ignore : taille de rendu hors des images (une fois)");
		return;
	}
	if (!IsDepth32(depth.format)) {
		std::printf("%s : profondeur au format %d non prise en charge, entrees du jeu abandonnees\n", m_name,
		            static_cast<int>(depth.format));
		std::fflush(stdout);
		m_failed = true;
		return;
	}
	if ((depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 || (motion.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
		OnceNote(m_name, m_said_usage, "releve ignore : image du jeu sans usage de copie (une fois)");
		return;
	}
	std::scoped_lock lock(m_mutex);
	if (!m_active) {
		return;
	}
	if (!m_ready) {
		const bool ok =
		    CreateImage(*m_graphics, m_depth, VK_FORMAT_R32_SFLOAT, m_extent, m_extra_usage, m_views) &&
		    CreateImage(*m_graphics, m_motion, motion.format, m_extent, m_extra_usage, m_views) &&
		    CreateStaging(*m_graphics, VkDeviceSize {m_extent.width} * m_extent.height * 4, m_staging, m_staging_mem);
		if (!ok) {
			OnceNote(m_name, m_said_format, "images des entrees du jeu non creees, retour aux images neutres");
			m_failed = true;
			return;
		}
		m_ready = true;
		std::printf("%s : entrees du jeu en place (profondeur %d -> R32F, vecteurs %d, %ux%u)\n", m_name,
		            static_cast<int>(depth.format), static_cast<int>(motion.format), width, height);
		std::fflush(stdout);
	}
	if (motion.format != m_motion.info.format) {
		OnceNote(m_name, m_said_motion, "releve ignore : format des vecteurs change (une fois)");
		return;
	}
	const auto&    d            = VULKAN_HPP_DEFAULT_DISPATCHER;
	const auto     depth_aspect = depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT
	                                  ? VkImageAspectFlags {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT}
	                                  : VkImageAspectFlags {VK_IMAGE_ASPECT_DEPTH_BIT};
	constexpr auto ro           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	constexpr auto src          = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	constexpr auto dst          = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	VkBufferImageCopy to_buffer {};
	to_buffer.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
	to_buffer.imageExtent      = {width, height, 1};

	// Profondeur : image du jeu -> tampon -> R32F.
	BufferBarrier(cmd, m_staging, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
	ImageBarrier(cmd, depth.image, depth_aspect, ro, src, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	d.vkCmdCopyImageToBuffer(cmd, depth.image, src, m_staging, 1, &to_buffer);
	ImageBarrier(cmd, depth.image, depth_aspect, src, ro, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
	BufferBarrier(cmd, m_staging, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	ImageBarrier(cmd, m_depth.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, dst, 0,
	             VK_ACCESS_TRANSFER_WRITE_BIT);
	VkBufferImageCopy to_image = to_buffer;
	to_image.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	d.vkCmdCopyBufferToImage(cmd, m_staging, m_depth.image, dst, 1, &to_image);
	ImageBarrier(cmd, m_depth.image, VK_IMAGE_ASPECT_COLOR_BIT, dst, ro, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_ACCESS_SHADER_READ_BIT);

	// Vecteurs : copie directe (meme format).
	ImageBarrier(cmd, motion.image, VK_IMAGE_ASPECT_COLOR_BIT, ro, src, VK_ACCESS_SHADER_READ_BIT,
	             VK_ACCESS_TRANSFER_READ_BIT);
	ImageBarrier(cmd, m_motion.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, dst, 0,
	             VK_ACCESS_TRANSFER_WRITE_BIT);
	VkImageCopy region {};
	region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.extent         = {width, height, 1};
	d.vkCmdCopyImage(cmd, motion.image, src, m_motion.image, dst, 1, &region);
	ImageBarrier(cmd, motion.image, VK_IMAGE_ASPECT_COLOR_BIT, src, ro, VK_ACCESS_TRANSFER_READ_BIT,
	             VK_ACCESS_SHADER_READ_BIT);
	ImageBarrier(cmd, m_motion.image, VK_IMAGE_ASPECT_COLOR_BIT, dst, ro, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_ACCESS_SHADER_READ_BIT);

	m_pending.valid        = true;
	m_pending.width        = width;
	m_pending.height       = height;
	m_pending.jitter_uv[0] = jitter_uv[0];
	m_pending.jitter_uv[1] = jitter_uv[1];
	m_pending.camera       = m_camera_valid;
	std::memcpy(m_pending.cam, m_camera, sizeof(m_pending.cam));
	m_camera_valid = false;
	m_captures++;
}

bool Capture::Take(Frame& out, uint32_t max_stale) {
	std::scoped_lock lock(m_mutex);
	if (m_pending.valid) {
		m_used          = m_pending;
		m_pending.valid = false;
		m_stale         = 0;
	} else if (m_stale < 99) {
		m_stale++;
	}
	if (m_ready && m_used.valid && m_stale <= max_stale) {
		out = m_used;
		return true;
	}
	return false;
}

} // namespace Libs::Graphics::FrameGenInputs
