/**************************************************************************/
/*  stochastic_lighting.h                                                 */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include "servers/rendering/renderer_rd/pipeline_deferred_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/stochastic_lighting.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/stochastic_lighting_denoise.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

#define RB_SCOPE_STOCHASTIC_LIGHTING SNAME("rb_stochastic_lighting")

#define RB_STOCHASTIC_LIGHTING SNAME("lighting")
#define RB_STOCHASTIC_LIGHTING_RATIO SNAME("ratio")
#define RB_STOCHASTIC_LIGHTING_HISTORY_0 SNAME("history_0")
#define RB_STOCHASTIC_LIGHTING_HISTORY_1 SNAME("history_1")

namespace RendererRD {

class StochasticLighting {
public:
	static constexpr uint32_t MAX_SAMPLES = 8; // Must match the shader.

	// Layers of the output texture. Must match the scene shader.
	enum Layer {
		LAYER_DIFFUSE,
		LAYER_SPECULAR,
		LAYER_MAX,
	};

	enum DenoiserQuality {
		DENOISER_QUALITY_DISABLED,
		DENOISER_QUALITY_LOW,
		DENOISER_QUALITY_MEDIUM,
		DENOISER_QUALITY_HIGH,
	};

	// State that must be kept for each viewport.
	struct RenderBuffers {
		uint32_t history_index = 0;
		bool history_orthogonal = false;
		bool history_valid = false; // Must be set to `false` if a frame is rendered without stochastic lighting.
	};

	struct Settings {
		Projection projection; // Must be the one used to render the depth buffer, including depth correction and jitter.
		bool orthogonal = false;
		float z_far = 0.0;

		// Only used by the denoiser.
		Projection previous_projection;
		Transform3D view_to_previous_view;
		DenoiserQuality denoiser_quality = DENOISER_QUALITY_DISABLED;

		RID normal_roughness;
		RID omni_light_buffer;
		RID spot_light_buffer;
		// Only lights starting from these indices are sampled.
		uint32_t first_omni_light = 0;
		uint32_t first_spot_light = 0;

		RID cluster_buffer;
		uint32_t cluster_size = 0;
		uint32_t max_cluster_elements = 0;

		uint32_t sample_count = 1;
		uint32_t frame = 0;
		bool debug_samples = false;
	};

	StochasticLighting();
	~StochasticLighting();

	void process(Ref<RenderSceneBuffersRD> p_render_buffers, RenderBuffers &r_state, const Settings &p_settings);

private:
	enum Flags {
		FLAG_DEBUG_SAMPLES = 1 << 0,
	};

	// Must match the shader.
	struct PushConstant {
		float inv_projection[16];

		int32_t screen_size[2];
		uint32_t cluster_shift;
		uint32_t cluster_width;

		uint32_t cluster_type_size;
		uint32_t max_cluster_element_count_div_32;
		uint32_t first_omni_light;
		uint32_t first_spot_light;

		float z_far;
		uint32_t sample_count;
		uint32_t frame_and_flags;
		uint32_t pad;
	};
	static_assert(sizeof(PushConstant) <= 128, "Push constant can't be larger than 128 bytes.");

	enum SampleMode {
		SAMPLE_MODE_DEFAULT,
		SAMPLE_MODE_DENOISER,
		SAMPLE_MODE_MAX,
	};

	enum DenoiseMode {
		DENOISE_MODE_TEMPORAL,
		DENOISE_MODE_SPATIAL,
		DENOISE_MODE_MAX,
	};

	enum HistoryLayer {
		HISTORY_LAYER_DIFFUSE,
		HISTORY_LAYER_SPECULAR,
		HISTORY_LAYER_SURFACE,
		HISTORY_LAYER_MAX,
	};

	enum DenoiseFlags {
		DENOISE_FLAG_ORTHOGONAL = 1 << 0,
		DENOISE_FLAG_HISTORY_VALID = 1 << 1,
	};

	enum SpatialFlags {
		SPATIAL_FLAG_FIRST = 1 << 0,
		SPATIAL_FLAG_LAST = 1 << 1,
	};

	// Must match the shader.
	struct DenoiseUBO {
		float view_to_previous_view[16];
		float previous_projection[16];
		float view_position_params[4];
		float previous_view_position_params[4];
		float depth_params[4];
		int32_t screen_size[2];
		uint32_t flags;
		uint32_t pad;
	};

	// Must match the shader.
	struct SpatialPushConstant {
		int32_t step_size;
		uint32_t flags;
		uint32_t pad[2];
	};

	StochasticLightingShaderRD shader;
	RID shader_version;
	PipelineDeferredRD pipelines[SAMPLE_MODE_MAX];

	StochasticLightingDenoiseShaderRD denoise_shader;
	RID denoise_shader_version;
	PipelineDeferredRD denoise_pipelines[DENOISE_MODE_MAX];
	RID denoise_uniform_buffer;

	void _denoise(Ref<RenderSceneBuffersRD> p_render_buffers, RenderBuffers &r_state, const Settings &p_settings);
};

} // namespace RendererRD
