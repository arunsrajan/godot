#[compute]

#version 460

#VERSION_DEFINES

#ifdef USE_RAY_TRACED_SHADOWS
#extension GL_EXT_ray_query : enable
#endif

// Stochastic direct lighting.
//
// Rather than shading every light in the cluster for each pixel, this is split in two passes:
//
// 1. MODE_TILES: Makes a list of lights for each tile of 8x8 pixels, using the range of depth in it to discard most lights
//    that can't reach it. If there are too many lights, only the most important ones are always kept. The rest is
//    represented by a few that are randomly chosen each frame, and whose light is increased to make up for all others.
// 2. MODE_LIGHTING: Shades the lights in the list. Lights without shadows are simply added. For lights with shadows,
//    a fixed number of samples is distributed by importance, and shadows are only calculated for those.
//
// The estimate is unbiased: its average over many frames converges to the result of the light loops in the scene shader.
// The BRDF here must be kept in sync with `light_compute()` in `scene_forward_lights_inc.glsl`.
//
// The material color is not known at this point, so lighting is stored without it and the scene shader applies it:
// - Diffuse:  RGB is Lambert diffuse light, A is the ratio between Burley and Lambert.
// - Specular: RGB is specular light without the Fresnel term, A is the interpolation factor between F0 and F90.
//
// When using the denoiser (`USE_DENOISER`), the light that would arrive without any shadows is stored instead, which has
// no noise. Only the ratio between the estimate and this light has to be denoised (see `stochastic_lighting_denoise.glsl`).
// As a result, the denoiser can't blur or delay any lighting detail other than what is only known by the estimate. See
// "Combining Analytic Direct Illumination and Stochastic Shadows" by Heitz et al. for details on this technique.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "../light_data_inc.glsl"
#include "stochastic_lighting_inc.glsl"

#define M_PI 3.14159265359
#define MAX_SAMPLES 8
#define HALF_MAX 65504.0
#define FLT_MIN 1e-12
#define ROUGHNESS_MIN 0.045 // Same as in `half_inc.glsl` when using full precision, which the Forward+ scene shader does.

// Lights that are always evaluated by each pixel in a tile. Must be a multiple of 4.
#define TILE_MAX_LIGHTS 64
// Lights that are chosen to represent all others. Must be a multiple of 4 and `PIXEL_RANDOM_LIGHTS`.
#define TILE_RANDOM_LIGHTS 32
// How many of these are evaluated by each pixel. Different ones are used by each, so noise is not the same for the entire tile.
#define PIXEL_RANDOM_LIGHTS 4
// Lights in excess of `TILE_MAX_LIGHTS` to choose from. If there are even more, some are randomly discarded.
#define MAX_REMAINING_LIGHTS 128

// Layers of the tile texture. Must match `TILE_LAYERS` in the header.
#define TILE_LAYER_HEADER 0 // Light count, whether there are random lights, visible lights in the last frame.
// Radiance of all lights represented by the random ones, as order 1 spherical harmonics. One layer for each color channel.
#define TILE_LAYER_RANDOM_RADIANCE 1
#define TILE_LAYER_LIGHTS 4
#define TILE_LAYER_RANDOM_LIGHTS (TILE_LAYER_LIGHTS + TILE_MAX_LIGHTS / 4)
#define TILE_LAYER_RANDOM_WEIGHTS (TILE_LAYER_RANDOM_LIGHTS + TILE_RANDOM_LIGHTS / 4)

#define SPOT_LIGHT_BIT 0x80000000u

#define FLAG_ORTHOGONAL 1u
#define FLAG_DEBUG_SAMPLES 2u
#define FLAG_VISIBLE_LIGHTS_VALID 4u
#define FLAG_FILTER_SHADOWS 8u
#define FLAG_SCREEN_SPACE_SHADOWS 16u
#define FLAG_PROJECTOR_MIPMAPS 32u

layout(set = 0, binding = 0, std140) uniform Params {
	vec4 view_position_params; // Scale and offset from UV to view position at depth 1.0.
	vec4 depth_params; // To get the view space depth from the depth buffer: -(depth * x + y) / (depth * z + w).

	ivec2 screen_size;
	uint cluster_shift;
	uint cluster_width;

	uint cluster_type_size;
	uint max_cluster_element_count_div_32;
	uint first_omni_light;
	uint first_spot_light;

	float z_far;
	uint sample_count;
	uint frame;
	uint flags;

	vec2 shadow_atlas_pixel_size;
	uint pad0;
	uint pad1;

	vec4 view_to_ray_traced_shadow_scene[3]; // Rows of the matrix.
}
params;

layout(set = 0, binding = 1) uniform sampler2D depth_buffer;

layout(set = 0, binding = 2, std430) restrict readonly buffer OmniLights {
	LightData data[];
}
omni_lights;

layout(set = 0, binding = 3, std430) restrict readonly buffer SpotLights {
	LightData data[];
}
spot_lights;

#ifdef MODE_TILES

layout(set = 0, binding = 4, std430) restrict readonly buffer ClusterBuffer {
	uint data[];
}
cluster_buffer;

layout(rgba32ui, set = 0, binding = 5) uniform restrict writeonly uimage2DArray tiles;
layout(set = 0, binding = 6) uniform usampler2DArray previous_visible_lights;

#endif // MODE_TILES

#ifdef MODE_LIGHTING

layout(set = 0, binding = 4) uniform sampler2D normal_roughness_buffer;
layout(set = 0, binding = 5) uniform usampler2DArray tiles;
// One bit for each light that was not in shadow, using the ID of the light as index. Different lights may use the same ID.
layout(r32ui, set = 0, binding = 6) uniform restrict writeonly uimage2DArray visible_lights;
layout(set = 0, binding = 7) uniform sampler2DShadow shadow_atlas_compare;
layout(set = 0, binding = 8) uniform sampler2D shadow_atlas;

layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D diffuse_output;
layout(rgba16f, set = 0, binding = 10) uniform restrict writeonly image2D specular_output;

#ifdef USE_DENOISER
layout(rg32ui, set = 0, binding = 11) uniform restrict writeonly uimage2D ratio_output; // Diffuse and specular.
layout(r32ui, set = 0, binding = 12) uniform restrict writeonly uimage2D noisy_tiles; // Whether the ratio of any pixel is not 1.0.
#endif

#ifdef USE_PROJECTORS
layout(set = 0, binding = 14) uniform sampler2D projector_atlas;
#endif

#ifdef USE_RAY_TRACED_SHADOWS
layout(set = 0, binding = 13) uniform accelerationStructureEXT ray_traced_shadow_scene;
#endif

#endif // MODE_LIGHTING

uint hash_pcg(uint v) {
	uint state = v * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

float uint_to_unorm(uint v) {
	// Use the upper 24 bits so that the result is always below 1.0.
	return float(v >> 8u) * (1.0 / 16777216.0);
}

float luminance(vec3 color) {
	return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

float schlick_fresnel(float u) {
	float m = 1.0 - u;
	float m2 = m * m;
	return m2 * m2 * m;
}

float get_omni_attenuation(float dist, float inv_range, float decay) {
	float nd = dist * inv_range;
	nd *= nd;
	nd *= nd; // nd^4
	nd = max(1.0 - nd, 0.0);
	nd *= nd; // nd^2
	return nd * pow(max(dist, 0.0001), -decay);
}

float D_GGX(float NdotH, float alpha) {
	float a = NdotH * alpha;
	float k = alpha / max(1.0 - NdotH * NdotH + a * a, 1e-12);
	return min(k * k * (1.0 / M_PI), HALF_MAX);
}

float V_GGX(float NdotL, float NdotV, float alpha) {
	return min(0.5 / mix(2.0 * NdotL * NdotV, NdotL + NdotV, alpha), HALF_MAX);
}

vec3 get_view_position(vec2 pixel, float depth) {
	vec2 position = (pixel / vec2(params.screen_size)) * params.view_position_params.xy + params.view_position_params.zw;
	if (!bool(params.flags & FLAG_ORTHOGONAL)) {
		position *= depth;
	}
	return vec3(position, -depth);
}

// `raw_depth` must not be 0.0, as this is infinitely far away.
float get_view_depth(float raw_depth) {
	return -(raw_depth * params.depth_params.x + params.depth_params.y) / (raw_depth * params.depth_params.z + params.depth_params.w);
}

// Dynamic indexing of vectors is not supported everywhere.
uint get_component(uvec4 v, uint i) {
	uvec2 pair = i < 2 ? v.xy : v.zw;
	return (i & 1u) == 0 ? pair.x : pair.y;
}

LightData light_get(uint light_id) {
	if (bool(light_id & SPOT_LIGHT_BIT)) {
		return spot_lights.data[light_id & ~SPOT_LIGHT_BIT];
	} else {
		return omni_lights.data[light_id];
	}
}

#ifdef MODE_TILES

uint cluster_get_range_clip_mask(uint i, uint z_min, uint z_max) {
	int local_min = clamp(int(z_min) - int(i) * 32, 0, 31);
	int mask_width = min(int(z_max) - int(z_min), 32 - local_min);
	return bitfieldInsert(uint(0), uint(0xFFFFFFFF), local_min, mask_width);
}

uint random_state;

float get_random() {
	random_state = hash_pcg(random_state);
	return uint_to_unorm(random_state);
}

uint light_count = 0;
uint lights[TILE_MAX_LIGHTS];
float light_weights[TILE_MAX_LIGHTS];
uint weakest_light = 0;

uint remaining_light_count = 0;
uint remaining_lights[MAX_REMAINING_LIGHTS];
float remaining_light_weights[MAX_REMAINING_LIGHTS];
float remaining_merged_weights[MAX_REMAINING_LIGHTS]; // Includes the weight of discarded lights.
float remaining_weight_sum = 0.0;
// Radiance multiplied by the direction, and total radiance in W.
vec4 random_radiance_r = vec4(0.0);
vec4 random_radiance_g = vec4(0.0);
vec4 random_radiance_b = vec4(0.0);

vec3 tile_center;
vec3 tile_half_extents;
float tile_radius;

vec3 light_get_radiance(LightData light, float dist) {
	// The size of the tile must be considered, as the light may even be inside of it.
	return light.color * get_omni_attenuation(max(dist, tile_radius * 0.5), light.inv_radius, light.attenuation);
}

void add_remaining_light(uint light_id, float weight) {
	if (remaining_light_count < MAX_REMAINING_LIGHTS) {
		remaining_lights[remaining_light_count] = light_id;
		remaining_light_weights[remaining_light_count] = weight;
		remaining_merged_weights[remaining_light_count] = weight;
		remaining_light_count++;
	} else {
		// Keep one of two lights, with a probability relative to their weight. It represents both of them.
		uint index = min(uint(get_random() * float(MAX_REMAINING_LIGHTS)), MAX_REMAINING_LIGHTS - 1);
		remaining_merged_weights[index] += weight;
		if (get_random() * remaining_merged_weights[index] < weight) {
			remaining_lights[index] = light_id;
			remaining_light_weights[index] = weight;
		}
	}
	remaining_weight_sum += weight;

	LightData light = light_get(light_id);
	vec3 center_to_light = light.position - tile_center;
	float dist = length(center_to_light);
	vec3 radiance = light_get_radiance(light, dist);
	vec4 direction = vec4(center_to_light / max(dist, tile_radius * 0.5), 1.0);
	random_radiance_r += radiance.r * direction;
	random_radiance_g += radiance.g * direction;
	random_radiance_b += radiance.b * direction;
}

void add_light(uint light_id, bool is_spot) {
	LightData light = light_get(light_id);

	// Distance to the bounding box of the tile.
	vec3 center_to_light = light.position - tile_center;
	float dist = length(max(abs(center_to_light) - tile_half_extents, vec3(0.0)));
	if (dist * light.inv_radius >= 1.0) {
		return;
	}

	if (is_spot && light.cone_angle > 0.0) {
		// Distance from the bounding sphere of the tile to the cone.
		float along_cone = dot(-center_to_light, light.direction);
		float from_axis = sqrt(max(dot(center_to_light, center_to_light) - along_cone * along_cone, 0.0));
		float sin_angle = sqrt(max(1.0 - light.cone_angle * light.cone_angle, 0.0));
		if (along_cone < -tile_radius || light.cone_angle * from_axis - along_cone * sin_angle > tile_radius) {
			return;
		}
	}

	// This only affects noise, but can't be zero for any light that reaches the tile.
	float weight = max(dot(light_get_radiance(light, dist), vec3(1.0 / 3.0)), 1e-10);

	if (light_count < TILE_MAX_LIGHTS) {
		lights[light_count] = light_id;
		light_weights[light_count] = weight;
		if (weight < light_weights[weakest_light]) {
			weakest_light = light_count;
		}
		light_count++;
		return;
	}

	if (weight > light_weights[weakest_light]) {
		// Replace the weakest light.
		add_remaining_light(lights[weakest_light], light_weights[weakest_light]);
		lights[weakest_light] = light_id;
		light_weights[weakest_light] = weight;
		for (uint i = 0; i < TILE_MAX_LIGHTS; i++) {
			if (light_weights[i] < light_weights[weakest_light]) {
				weakest_light = i;
			}
		}
	} else {
		add_remaining_light(light_id, weight);
	}
}

void add_cluster_lights(uint cluster_offset, uint min_z, uint max_z, uint first_light, uint light_type_bit) {
	uint item_min = 0xFFFFFFFF;
	uint item_max = 0;
	for (uint z = min_z; z <= max_z; z++) {
		uint item_min_max = cluster_buffer.data[cluster_offset + params.max_cluster_element_count_div_32 + z];
		if ((item_min_max >> 16) != 0) { // Not empty.
			item_min = min(item_min, item_min_max & 0xFFFFu);
			item_max = max(item_max, item_min_max >> 16);
		}
	}

	// Lights that don't use stochastic lighting are stored first, skip them.
	item_min = max(item_min, first_light);
	if (item_min >= item_max) {
		return;
	}

	uint item_from = item_min >> 5;
	uint item_to = ((item_max - 1) >> 5) + 1;
	for (uint i = item_from; i < item_to; i++) {
		uint mask = cluster_buffer.data[cluster_offset + i];
		mask &= cluster_get_range_clip_mask(i, item_min, item_max);
		while (mask != 0) {
			uint bit = findLSB(mask);
			mask &= mask - 1;
			add_light((32 * i + bit) | light_type_bit, light_type_bit != 0);
		}
	}
}

void main() {
	ivec2 tile = ivec2(gl_GlobalInvocationID.xy);
	ivec2 from_pixel = tile * TILE_SIZE;
	if (any(greaterThanEqual(from_pixel, params.screen_size))) {
		return;
	}
	ivec2 to_pixel = min(from_pixel + TILE_SIZE, params.screen_size);

	float min_raw_depth = 1.0;
	float max_raw_depth = 0.0;
	for (int y = from_pixel.y; y < to_pixel.y; y++) {
		for (int x = from_pixel.x; x < to_pixel.x; x++) {
			float raw_depth = texelFetch(depth_buffer, ivec2(x, y), 0).r;
			if (raw_depth > 0.0) {
				min_raw_depth = min(min_raw_depth, raw_depth);
				max_raw_depth = max(max_raw_depth, raw_depth);
			}
		}
	}

	if (max_raw_depth == 0.0) { // There is no geometry here.
		imageStore(tiles, ivec3(tile, TILE_LAYER_HEADER), uvec4(0));
		return;
	}

	// Reverse-Z.
	float min_depth = get_view_depth(max_raw_depth);
	float max_depth = get_view_depth(min_raw_depth);

	vec3 min_position = vec3(1e20);
	vec3 max_position = vec3(-1e20);
	for (uint i = 0; i < 8; i++) {
		vec2 pixel = vec2(bool(i & 1) ? to_pixel.x : from_pixel.x, bool(i & 2) ? to_pixel.y : from_pixel.y);
		vec3 position = get_view_position(pixel, bool(i & 4) ? max_depth : min_depth);
		min_position = min(min_position, position);
		max_position = max(max_position, position);
	}
	tile_center = (min_position + max_position) * 0.5;
	// Avoid discarding lights due to a lack of precision.
	tile_half_extents = (max_position - min_position) * 0.5 + 0.001 * max_depth;
	tile_radius = length(tile_half_extents);

	random_state = hash_pcg(uint(tile.x) + hash_pcg(uint(tile.y) + hash_pcg(params.frame)));

	uvec2 cluster_pos = uvec2(from_pixel) >> params.cluster_shift;
	uint cluster_offset = (params.cluster_width * cluster_pos.y + cluster_pos.x) * (params.max_cluster_element_count_div_32 + 32);
	uint min_z = uint(clamp((min_depth / params.z_far) * 32.0, 0.0, 31.0));
	uint max_z = uint(clamp((max_depth / params.z_far) * 32.0, 0.0, 31.0));

	add_cluster_lights(cluster_offset, min_z, max_z, params.first_omni_light, 0);
	add_cluster_lights(cluster_offset + params.cluster_type_size, min_z, max_z, params.first_spot_light, SPOT_LIGHT_BIT);

	// Include surrounding tiles, as what is visible can move.
	uvec2 visible = uvec2(0);
	if (bool(params.flags & FLAG_VISIBLE_LIGHTS_VALID)) {
		ivec2 max_tile = (params.screen_size - 1) / TILE_SIZE;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				ivec2 other_tile = clamp(tile + ivec2(x, y), ivec2(0), max_tile);
				visible.x |= texelFetch(previous_visible_lights, ivec3(other_tile, 0), 0).r;
				visible.y |= texelFetch(previous_visible_lights, ivec3(other_tile, 1), 0).r;
			}
		}
	} else {
		visible = uvec2(0xFFFFFFFF);
	}

	bool has_random_lights = remaining_light_count > 0;
	imageStore(tiles, ivec3(tile, TILE_LAYER_HEADER), uvec4(light_count, uint(has_random_lights), visible));

	for (uint i = light_count; i < TILE_MAX_LIGHTS; i++) {
		lights[i] = 0;
	}
	for (uint i = 0; i < TILE_MAX_LIGHTS / 4; i++) {
		uint j = i * 4;
		imageStore(tiles, ivec3(tile, TILE_LAYER_LIGHTS + i), uvec4(lights[j], lights[j + 1], lights[j + 2], lights[j + 3]));
	}

	if (has_random_lights) {
		imageStore(tiles, ivec3(tile, TILE_LAYER_RANDOM_RADIANCE), floatBitsToUint(random_radiance_r));
		imageStore(tiles, ivec3(tile, TILE_LAYER_RANDOM_RADIANCE + 1), floatBitsToUint(random_radiance_g));
		imageStore(tiles, ivec3(tile, TILE_LAYER_RANDOM_RADIANCE + 2), floatBitsToUint(random_radiance_b));

		// Systematic sampling: this uses evenly spaced positions with the same random offset, so a single iteration is enough.
		uint light_index = 0;
		float cumulative_weight = remaining_merged_weights[0];
		float offset = get_random();
		for (uint i = 0; i < TILE_RANDOM_LIGHTS / 4; i++) {
			uvec4 ids;
			vec4 weights;
			for (uint j = 0; j < 4; j++) {
				float position = (float(i * 4 + j) + offset) / float(TILE_RANDOM_LIGHTS) * remaining_weight_sum;
				while (position >= cumulative_weight && light_index < remaining_light_count - 1) {
					light_index++;
					cumulative_weight += remaining_merged_weights[light_index];
				}
				// Shift previous values, as dynamic indexing of vectors is not supported everywhere.
				ids = uvec4(ids.yzw, remaining_lights[light_index]);
				// Divide by the probability of having chosen this light.
				weights = vec4(weights.yzw, remaining_weight_sum / remaining_light_weights[light_index]);
			}
			imageStore(tiles, ivec3(tile, TILE_LAYER_RANDOM_LIGHTS + i), ids);
			imageStore(tiles, ivec3(tile, TILE_LAYER_RANDOM_WEIGHTS + i), floatBitsToUint(weights));
		}
	}
}

#endif // MODE_TILES

#ifdef MODE_LIGHTING

#define MAX_CANDIDATES (TILE_MAX_LIGHTS + PIXEL_RANDOM_LIGHTS)

struct Surface {
	vec3 position;
	vec3 normal;
	vec3 view;
	float roughness;
	float diffuse_roughness; // Diffuse doesn't need a minimum value.
	float NdotV;
};

struct LightSample {
	vec3 radiance; // Light color multiplied by attenuation.
	vec3 direction;
	float size; // Offset added to the cosines to approximate the size of the light.
	float specular_amount;
};

// Sum of the light from multiple lights, multiplied by the BRDF.
struct Lighting {
	vec3 diffuse;
	float diffuse_burley_luminance;
	vec3 specular;
	float specular_fresnel_luminance;
};

#ifdef USE_PROJECTORS
// How much the position changes between pixels.
vec3 position_ddx;
vec3 position_ddy;

vec3 get_position_derivative(ivec2 pixel, ivec2 offset, vec3 position) {
	// Use the neighbor with the most similar depth, as the other one may be part of another object.
	vec3 best = vec3(0.0);
	float best_difference = 1e20;
	for (int i = -1; i <= 1; i += 2) {
		ivec2 neighbor = pixel + offset * i;
		if (any(lessThan(neighbor, ivec2(0))) || any(greaterThanEqual(neighbor, params.screen_size))) {
			continue;
		}
		float raw_depth = texelFetch(depth_buffer, neighbor, 0).r;
		if (raw_depth == 0.0) {
			continue;
		}
		vec3 difference = (get_view_position(vec2(neighbor) + 0.5, get_view_depth(raw_depth)) - position) * float(i);
		if (abs(difference.z) < best_difference) {
			best = difference;
			best_difference = abs(difference.z);
		}
	}
	return best;
}

// UV relative to the region of the projector in the atlas.
vec2 get_projector_uv(LightData light, bool is_spot, vec3 position) {
	vec4 projected = light.shadow_matrix * vec4(position, 1.0);
	if (is_spot) {
		return projected.xy / projected.w * light.projector_rect.zw;
	}
	vec3 direction = normalize(projected.xyz);
	return (direction.xy / (1.0 + abs(direction.z)) * 0.5 + 0.5) * light.projector_rect.zw;
}

// Must match `light_process_omni()` and `light_process_spot()` in `scene_forward_lights_inc.glsl`.
vec3 get_projector_color(LightData light, bool is_spot, vec3 position) {
	vec2 uv = get_projector_uv(light, is_spot, position);
	vec2 offset = light.projector_rect.xy;
	if (!is_spot) {
		if ((light.shadow_matrix * vec4(position, 1.0)).z >= 0.0) {
			offset.y += light.projector_rect.w;
		}
		// Prevent bleeding from neighboring regions of the atlas.
		vec2 texel_size = 1.0 / vec2(textureSize(projector_atlas, 0));
		uv = clamp(uv, texel_size * 0.5, light.projector_rect.zw - texel_size * 0.5);
	}

	vec4 color;
	if (bool(params.flags & FLAG_PROJECTOR_MIPMAPS)) {
		vec2 uv_ddx = get_projector_uv(light, is_spot, position + position_ddx) - uv;
		vec2 uv_ddy = get_projector_uv(light, is_spot, position + position_ddy) - uv;
		color = textureGrad(projector_atlas, uv + offset, uv_ddx, uv_ddy);
	} else {
		color = textureLod(projector_atlas, uv + offset, 0.0);
	}
	return color.rgb * color.a;
}
#endif // USE_PROJECTORS

LightSample light_sample_get(LightData light, bool is_spot, vec3 position) {
	vec3 light_rel_vec = light.position - position;
	float light_length = length(light_rel_vec);

	LightSample light_sample;
	light_sample.direction = light_rel_vec / max(light_length, 1e-6);
	light_sample.specular_amount = light.specular_amount;

	float attenuation = get_omni_attenuation(light_length, light.inv_radius, light.attenuation);
	if (is_spot) {
		float scos = max(dot(-light_sample.direction, light.direction), light.cone_angle);
		float spot_rim = max(1e-4, (1.0 - scos) / (1.0 - light.cone_angle));
		attenuation *= max(1.0 - pow(spot_rim, light.cone_attenuation), 0.0);
	}
	light_sample.radiance = light.color * attenuation;
#ifdef USE_PROJECTORS
	if (attenuation > 0.0 && light.projector_rect != vec4(0.0)) {
		light_sample.radiance *= get_projector_color(light, is_spot, position);
	}
#endif

	light_sample.size = 0.0;
	if (light.size > 0.0) {
		float t = light.size / max(0.001, light_length);
		light_sample.size = max(1.0 - 1.0 / sqrt(1.0 + t * t), 0.0);
	}

	return light_sample;
}

// Adds a light, whose radiance is multiplied by the given weight. Must match `light_compute()` in `scene_forward_lights_inc.glsl`.
void lighting_add(inout Lighting lighting, LightSample light_sample, Surface surface, float weight) {
	vec3 radiance = light_sample.radiance * weight;
	float radiance_luminance = luminance(radiance);
	float alpha = surface.roughness * surface.roughness;

	vec3 H = normalize(surface.view + light_sample.direction);
	float NdotL = clamp(light_sample.size + dot(surface.normal, light_sample.direction), 0.0, 1.0);
	float NdotH = clamp(light_sample.size + dot(surface.normal, H), 0.0, 1.0);
	float LdotH = clamp(light_sample.size + dot(light_sample.direction, H), 0.0, 1.0);

	float lambert = NdotL * (1.0 / M_PI);
	float FD90_minus_1 = 2.0 * LdotH * LdotH * surface.diffuse_roughness - 0.5;
	float burley = lambert * (1.0 + FD90_minus_1 * schlick_fresnel(surface.NdotV)) * (1.0 + FD90_minus_1 * schlick_fresnel(NdotL));
	lighting.diffuse += radiance * lambert;
	lighting.diffuse_burley_luminance += radiance_luminance * burley;

	float specular_brdf = NdotL * D_GGX(NdotH, alpha) * V_GGX(NdotL, surface.NdotV, alpha) * light_sample.specular_amount;
	lighting.specular += radiance * specular_brdf;
	lighting.specular_fresnel_luminance += radiance_luminance * specular_brdf * schlick_fresnel(LdotH);
}

void lighting_store(Lighting lighting, ivec2 pixel) {
	float diffuse_luminance = luminance(lighting.diffuse);
	float specular_luminance = luminance(lighting.specular);
	float burley_ratio = diffuse_luminance > 0.0 ? lighting.diffuse_burley_luminance / diffuse_luminance : 1.0;
	float fresnel_factor = specular_luminance > 0.0 ? lighting.specular_fresnel_luminance / specular_luminance : 0.0;

	imageStore(diffuse_output, pixel, vec4(min(lighting.diffuse, vec3(HALF_MAX)), burley_ratio));
	imageStore(specular_output, pixel, vec4(min(lighting.specular, vec3(HALF_MAX)), fresnel_factor));
}

void lighting_add(inout Lighting lighting, Lighting other) {
	lighting.diffuse += other.diffuse;
	lighting.diffuse_burley_luminance += other.diffuse_burley_luminance;
	lighting.specular += other.specular;
	lighting.specular_fresnel_luminance += other.specular_fresnel_luminance;
}

float lighting_get_importance(Lighting lighting) {
	// F0 is not known, so assume a value between dielectrics and metals.
	return luminance(lighting.diffuse) + luminance(lighting.specular) * 0.2;
}

/* Shadows */

// Unlike in the scene shader, a single random sample is taken from the filter, whose average is about the same.
vec2 get_random_disk_sample(vec2 random) {
	float angle = random.x * 2.0 * M_PI;
	return vec2(cos(angle), sin(angle)) * sqrt(random.y);
}

#define BLOCKER_SAMPLES 4

vec2 get_blocker_disk_sample(uint i, vec2 random) {
	// Vogel disk.
	float angle = (random.x + float(i) * 0.38196601125) * 2.0 * M_PI;
	return vec2(cos(angle), sin(angle)) * sqrt((float(i) + 0.5) / float(BLOCKER_SAMPLES));
}

vec2 get_paraboloid_uv(vec3 direction, vec4 uv_rect, vec2 flip_offset) {
	if (direction.z >= 0.0) {
		uv_rect.xy += flip_offset;
	}
	return uv_rect.xy + (direction.xy / (1.0 + abs(direction.z)) * 0.5 + 0.5) * uv_rect.zw;
}

float get_omni_shadow(LightData light, Surface surface, vec2 random) {
	vec4 uv_rect = light.atlas_rect;
	uv_rect.xy += params.shadow_atlas_pixel_size;
	uv_rect.zw -= params.shadow_atlas_pixel_size * 2.0;
	// Omni lights store the offset between the two paraboloid regions here.
	vec2 flip_offset = light.direction.xy;

	vec3 local_position = (light.shadow_matrix * vec4(surface.position, 1.0)).xyz;
	float shadow_length = length(local_position);
	vec3 shadow_direction = local_position / max(shadow_length, 1e-6);
	vec3 local_normal = normalize(mat3(light.shadow_matrix) * surface.normal);
	vec3 normal_bias = local_normal * light.shadow_normal_bias * (1.0 - abs(dot(local_normal, shadow_direction)));

	if (light.soft_shadow_size > 0.0) {
		vec3 v0 = abs(shadow_direction.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
		vec3 tangent = normalize(cross(v0, shadow_direction));
		vec3 bitangent = normalize(cross(tangent, shadow_direction));
		tangent *= light.soft_shadow_size * light.soft_shadow_scale;
		bitangent *= light.soft_shadow_size * light.soft_shadow_scale;
		float depth = 1.0 - shadow_length * light.inv_radius;

		float blocker_count = 0.0;
		float blocker_average = 0.0;
		for (uint i = 0; i < BLOCKER_SAMPLES; i++) {
			vec2 disk = get_blocker_disk_sample(i, random);
			vec3 direction = normalize(local_position + tangent * disk.x + bitangent * disk.y);
			float blocker_depth = textureLod(shadow_atlas, get_paraboloid_uv(direction, uv_rect, flip_offset), 0.0).r;
			if (blocker_depth > depth) {
				blocker_average += blocker_depth;
				blocker_count += 1.0;
			}
		}
		if (blocker_count == 0.0) {
			return 1.0;
		}
		blocker_average /= blocker_count;
		float penumbra = (blocker_average - depth) / (1.0 - blocker_average);

		vec2 disk = get_random_disk_sample(random) * penumbra;
		vec3 direction = normalize(local_position + tangent * disk.x + bitangent * disk.y);
		direction = normalize(direction + normal_bias);
		depth += light.inv_radius * light.shadow_bias;
		return textureLod(shadow_atlas_compare, vec3(get_paraboloid_uv(direction, uv_rect, flip_offset), depth), 0.0);
	}

	vec3 direction = normalize(shadow_direction + normal_bias);
	if (direction.z >= 0.0) {
		uv_rect.xy += flip_offset;
		flip_offset *= -1.0;
	}
	float direction_z = 1.0 + abs(direction.z);
	vec2 coord = direction.xy / direction_z;
	float depth = 1.0 - (shadow_length - light.shadow_bias) * light.inv_radius;

	bool flip = false;
	if (bool(params.flags & FLAG_FILTER_SHADOWS)) {
		coord += (light.soft_shadow_scale / direction_z) * 2.0 * params.shadow_atlas_pixel_size / uv_rect.zw * get_random_disk_sample(random);
		float length_squared = dot(coord, coord);
		if (length_squared > 1.0) {
			coord *= 2.0 / sqrt(length_squared) - 1.0;
			flip = true;
		}
	}

	vec2 uv = uv_rect.xy + (coord * 0.5 + 0.5) * uv_rect.zw;
	if (flip) {
		uv += flip_offset;
	}
	return textureLod(shadow_atlas_compare, vec3(uv, depth), 0.0);
}

float get_spot_shadow(LightData light, Surface surface, vec2 random) {
	vec3 light_rel_vec = light.position - surface.position;
	float light_length = length(light_rel_vec);
	vec3 normal_bias = surface.normal * light_length * light.shadow_normal_bias * (1.0 - abs(dot(surface.normal, light_rel_vec / max(light_length, 1e-6))));

	vec4 splane = light.shadow_matrix * vec4(surface.position + normal_bias, 1.0);
	splane.z += light.shadow_bias;
	splane /= splane.w;
	vec2 uv = splane.xy * light.atlas_rect.zw + light.atlas_rect.xy;

	if (light.soft_shadow_size > 0.0) {
		float z_norm = dot(light.direction, -light_rel_vec) * light.inv_radius;
		float uv_size = light.soft_shadow_size * z_norm * light.soft_shadow_scale;
		vec2 clamp_max = light.atlas_rect.xy + light.atlas_rect.zw;

		float blocker_count = 0.0;
		float blocker_average = 0.0;
		for (uint i = 0; i < BLOCKER_SAMPLES; i++) {
			vec2 blocker_uv = clamp(uv + get_blocker_disk_sample(i, random) * uv_size, light.atlas_rect.xy, clamp_max);
			float blocker_depth = textureLod(shadow_atlas, blocker_uv, 0.0).r;
			if (blocker_depth > splane.z) {
				blocker_average += blocker_depth;
				blocker_count += 1.0;
			}
		}
		if (blocker_count == 0.0) {
			return 1.0;
		}
		blocker_average /= blocker_count;
		uv_size *= (blocker_average - z_norm) / (1.0 - blocker_average);
		uv = clamp(uv + get_random_disk_sample(random) * uv_size, light.atlas_rect.xy, clamp_max);
	} else if (bool(params.flags & FLAG_FILTER_SHADOWS)) {
		uv += light.soft_shadow_scale * params.shadow_atlas_pixel_size * get_random_disk_sample(random);
	}

	return textureLod(shadow_atlas_compare, vec3(uv, splane.z), 0.0);
}

#ifdef USE_RAY_TRACED_SHADOWS
// This does the same as the functions in `ray_traced_shadow_inc.glsl`. However, some NVIDIA drivers compile this shader incorrectly when
// using them together with the denoiser, and no ray hits anything. Test any change to this shader on such a GPU, with and without the
// denoiser and projectors. Start the project at least twice, as this may only happen once the driver has cached the shader.
float get_ray_traced_shadow(LightData light, Surface surface, vec2 random) {
	// Avoid self-shadowing. The error of the position, and of meshes that are rasterized with a lower level of detail, is relative to the size of a pixel.
	float depth = bool(params.flags & FLAG_ORTHOGONAL) ? 1.0 : -surface.position.z;
	float pixel_size = depth * abs(params.view_position_params.x) / float(params.screen_size.x);
	vec3 origin = surface.position + surface.normal * (pixel_size * 1.5 + 0.0005);

	vec3 ray = light.position - origin;
	float ray_length = max(length(ray), 1e-6);
	if (light.soft_shadow_size > 0.0) {
		// Choose a random point on the light, as seen from the surface.
		vec3 direction = ray / ray_length;
		vec3 v0 = abs(direction.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
		vec3 tangent = normalize(cross(v0, direction));
		vec3 bitangent = cross(tangent, direction);
		vec2 disk = get_random_disk_sample(random) * light.soft_shadow_size;
		ray += tangent * disk.x + bitangent * disk.y;
	}

	// Same distance as shadow maps, so that shadows are not affected by geometry around the light.
	float end = 1.0 - min(0.005 / (light.inv_radius * ray_length), 0.5);

	origin = vec3(
			dot(params.view_to_ray_traced_shadow_scene[0], vec4(origin, 1.0)),
			dot(params.view_to_ray_traced_shadow_scene[1], vec4(origin, 1.0)),
			dot(params.view_to_ray_traced_shadow_scene[2], vec4(origin, 1.0)));
	ray = vec3(
			dot(params.view_to_ray_traced_shadow_scene[0].xyz, ray),
			dot(params.view_to_ray_traced_shadow_scene[1].xyz, ray),
			dot(params.view_to_ray_traced_shadow_scene[2].xyz, ray));

	// Only hit faces that are visible from the light. As rays go towards the light, these are hit from behind. However, front faces
	// are counter-clockwise for rays, while they are clockwise when rasterizing, so they are considered to be front faces here.
	uint flags = gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT;
	flags |= light.ray_traced_shadow > 1.5 ? gl_RayFlagsCullFrontFacingTrianglesEXT : gl_RayFlagsCullBackFacingTrianglesEXT;

	rayQueryEXT query;
	rayQueryInitializeEXT(query, ray_traced_shadow_scene, flags, 0xFF, origin, 0.0, ray, end);
	rayQueryProceedEXT(query);
	return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}
#endif

// Traces a short ray in screen space, to find detail that is too small for shadow maps.
float get_screen_space_shadow(vec3 light_position, Surface surface, float random) {
	const uint STEPS = 8;
	float depth = -surface.position.z;
	float max_length = 0.05 * depth;
	float thickness = 0.02 * depth;

	vec3 ray = light_position - surface.position;
	ray *= min(max_length / max(length(ray), 1e-6), 1.0);
	vec3 origin = surface.position + surface.normal * 0.002 * depth;

	for (uint i = 0; i < STEPS; i++) {
		vec3 position = origin + ray * ((float(i) + random) / float(STEPS));
		if (position.z >= 0.0) {
			break;
		}
		vec2 plane_position = bool(params.flags & FLAG_ORTHOGONAL) ? position.xy : position.xy / -position.z;
		vec2 uv = (plane_position - params.view_position_params.zw) / params.view_position_params.xy;
		if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) {
			break;
		}
		float raw_depth = texelFetch(depth_buffer, ivec2(uv * vec2(params.screen_size)), 0).r;
		if (raw_depth == 0.0) {
			continue;
		}
		float behind = -position.z - get_view_depth(raw_depth);
		// Avoid self-shadowing.
		if (behind > 0.001 * depth && behind < thickness) {
			return 0.0;
		}
	}
	return 1.0;
}

/* Lighting */

// Workgroups are the same as tiles.
shared uint shared_visible_lights[2];
#ifdef USE_DENOISER
shared uint shared_noisy;
#endif

void shade_pixel(ivec2 pixel, ivec2 tile) {
	float raw_depth = texelFetch(depth_buffer, pixel, 0).r;
	uvec4 tile_header = texelFetch(tiles, ivec3(tile, TILE_LAYER_HEADER), 0);
	uint light_count = tile_header.x;
	bool has_random_lights = bool(tile_header.y);

	if (raw_depth == 0.0 || light_count == 0) { // Nothing to shade, or no lights.
		imageStore(diffuse_output, pixel, vec4(0.0));
		imageStore(specular_output, pixel, vec4(0.0));
#ifdef USE_DENOISER
		imageStore(ratio_output, pixel, uvec4(RATIO_NOT_LIT));
#endif
		return;
	}

	vec4 normal_roughness = texelFetch(normal_roughness_buffer, pixel, 0);

	Surface surface;
	surface.position = get_view_position(vec2(pixel) + 0.5, get_view_depth(raw_depth));
	surface.normal = normalize(normal_roughness.xyz * 2.0 - 1.0);
	surface.view = -normalize(surface.position);
#ifdef USE_PROJECTORS
	// Don't move this to where it's used. Some NVIDIA drivers then compile the shader incorrectly, see `get_ray_traced_shadow()`.
	position_ddx = get_position_derivative(pixel, ivec2(1, 0), surface.position);
	position_ddy = get_position_derivative(pixel, ivec2(0, 1), surface.position);
#endif
	// The upper half of the range is used by dynamic objects.
	surface.diffuse_roughness = (normal_roughness.w > 0.5 ? 1.0 - normal_roughness.w : normal_roughness.w) / (127.0 / 255.0);
	surface.roughness = clamp(surface.diffuse_roughness, ROUGHNESS_MIN, 1.0);
	surface.NdotV = max(dot(surface.normal, surface.view), 1e-4);

	uint random_state = hash_pcg(uint(pixel.x) + hash_pcg(uint(pixel.y) + hash_pcg(params.frame)));

	const Lighting no_lighting = Lighting(vec3(0.0), 0.0, vec3(0.0), 0.0);
	Lighting lighting = no_lighting; // The estimate.
	Lighting unshadowed_lighting = no_lighting; // Without shadows or noise, only used by the denoiser.

	// Lights whose shadow must be sampled.
	uint candidate_count = 0;
	uint candidates[MAX_CANDIDATES];
	float candidate_light_weights[MAX_CANDIDATES];
	float candidate_weights[MAX_CANDIDATES];
	float candidate_weight_sum = 0.0;

	uint evaluated_light_count = light_count + (has_random_lights ? PIXEL_RANDOM_LIGHTS : 0);
	uvec4 light_ids;
	for (uint i = 0; i < evaluated_light_count; i++) {
		bool is_random = i >= light_count;
		uint light_id;
		float light_weight;
		if (is_random) {
			// Distribute them over the entire list, as it's sorted.
			const uint interval = TILE_RANDOM_LIGHTS / PIXEL_RANDOM_LIGHTS;
			uint index = (random_state >> 16) % interval + (i - light_count) * interval;
			light_id = get_component(texelFetch(tiles, ivec3(tile, TILE_LAYER_RANDOM_LIGHTS + index / 4), 0), index % 4);
			light_weight = uintBitsToFloat(get_component(texelFetch(tiles, ivec3(tile, TILE_LAYER_RANDOM_WEIGHTS + index / 4), 0), index % 4)) / float(PIXEL_RANDOM_LIGHTS);
		} else {
			if (i % 4 == 0) {
				light_ids = texelFetch(tiles, ivec3(tile, TILE_LAYER_LIGHTS + i / 4), 0);
			}
			light_id = get_component(light_ids, i % 4);
			light_weight = 1.0;
		}

		LightData light = light_get(light_id);
		LightSample light_sample = light_sample_get(light, bool(light_id & SPOT_LIGHT_BIT), surface.position);
		if (all(lessThanEqual(light_sample.radiance, vec3(0.0))) || light_sample.size + dot(surface.normal, light_sample.direction) <= 0.0) {
			continue;
		}

		Lighting light_lighting = no_lighting;
		lighting_add(light_lighting, light_sample, surface, light_weight);
		if (!is_random) {
			lighting_add(unshadowed_lighting, light_lighting);
		}

		if (light.shadow_opacity > 0.001) {
			float weight = lighting_get_importance(light_lighting);
			uint id = uint(light.stochastic_lighting_id);
			if (!bool((id < 32 ? tile_header.z : tile_header.w) & (1u << (id & 31u)))) {
				// Probably in shadow. It must still be sampled sometimes, to find out when that changes.
				weight *= 0.2;
			}
			if (weight > 0.0) {
				candidates[candidate_count] = light_id;
				candidate_light_weights[candidate_count] = light_weight;
				candidate_weights[candidate_count] = weight;
				candidate_weight_sum += weight;
				candidate_count++;
			}
		} else {
			lighting_add(lighting, light_lighting);
		}
	}

	bool debug_samples = bool(params.flags & FLAG_DEBUG_SAMPLES);
	vec3 debug_color = vec3(0.0);

	if (candidate_count > 0) {
		// Offset a low-discrepancy sequence by interleaved gradient noise,
		// so samples are well distributed both between neighboring pixels and over time.
		float noise = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))));
		noise = fract(noise + uint_to_unorm(params.frame * 2654435769u)); // 2^32 divided by the golden ratio.

		// Systematic sampling: this uses evenly spaced positions with the same random offset, so a single iteration is enough.
		uint candidate = 0;
		float cumulative_weight = candidate_weights[0];
		// If there are enough samples for all lights, use the same number for each instead, as this has less noise.
		bool sample_all = candidate_count <= params.sample_count;
		for (uint i = 0; i < params.sample_count; i++) {
			float weight;
			if (sample_all) {
				candidate = i % candidate_count;
				weight = 1.0 / float((params.sample_count - candidate - 1) / candidate_count + 1);
			} else {
				float position = (float(i) + noise) / float(params.sample_count) * candidate_weight_sum;
				while (position >= cumulative_weight && candidate < candidate_count - 1) {
					candidate++;
					cumulative_weight += candidate_weights[candidate];
				}
				// Divide by the probability of having selected this light.
				weight = candidate_weight_sum / (candidate_weights[candidate] * float(params.sample_count));
			}

			uint light_id = candidates[candidate];
			LightData light = light_get(light_id);
			bool is_spot = bool(light_id & SPOT_LIGHT_BIT);

			random_state = hash_pcg(random_state);
			vec2 random;
			random.x = uint_to_unorm(random_state);
			random_state = hash_pcg(random_state);
			random.y = uint_to_unorm(random_state);

			float shadow;
#ifdef USE_RAY_TRACED_SHADOWS
			if (light.ray_traced_shadow > 0.0) {
				shadow = get_ray_traced_shadow(light, surface, random);
			} else
#endif
			{
				shadow = is_spot ? get_spot_shadow(light, surface, random) : get_omni_shadow(light, surface, random);
			}
			if (shadow > 0.0 && bool(params.flags & FLAG_SCREEN_SPACE_SHADOWS)) {
				shadow *= get_screen_space_shadow(light.position, surface, random.y);
			}
			if (shadow > 0.0) {
				uint id = uint(light.stochastic_lighting_id);
				atomicOr(shared_visible_lights[id >> 5], 1u << (id & 31u));
			}
			shadow = mix(1.0, shadow, light.shadow_opacity);

			lighting_add(lighting, light_sample_get(light, is_spot, surface.position), surface, candidate_light_weights[candidate] * weight * shadow);

			if (debug_samples) {
				uint color_hash = hash_pcg(light_id + 1u);
				debug_color += vec3(uvec3(color_hash, color_hash >> 8u, color_hash >> 16u) & 0xFFu) / (255.0 * float(params.sample_count));
			}
		}
	}

	if (debug_samples) {
		imageStore(diffuse_output, pixel, vec4(debug_color, 1.0));
		imageStore(specular_output, pixel, vec4(0.0));
		return;
	}

#ifdef USE_DENOISER
	if (has_random_lights) {
		// The light from these is only known by the estimate. Add an approximation of all of them, so the ratio doesn't get too high
		// when there is little light other than that. This doesn't change the result, because it's also part of the ratio.
		// Approximation of the clamped cosine. It must be above zero, as light can still come from other directions.
		vec4 cosine = vec4(surface.normal * 0.5, 0.25);
		vec3 random_radiance;
		for (uint i = 0; i < 3; i++) {
			vec4 radiance = uintBitsToFloat(texelFetch(tiles, ivec3(tile, TILE_LAYER_RANDOM_RADIANCE + i), 0));
			random_radiance[i] = max(dot(radiance, cosine), radiance.w * 0.05) / M_PI;
		}
		unshadowed_lighting.diffuse += random_radiance;
		unshadowed_lighting.diffuse_burley_luminance += luminance(random_radiance);
		unshadowed_lighting.specular += random_radiance;
	}
	lighting_store(unshadowed_lighting, pixel);

	vec3 diffuse_ratio = mix(vec3(1.0), lighting.diffuse / max(unshadowed_lighting.diffuse, vec3(FLT_MIN)), greaterThan(unshadowed_lighting.diffuse, vec3(FLT_MIN)));
	vec3 specular_ratio = mix(vec3(1.0), lighting.specular / max(unshadowed_lighting.specular, vec3(FLT_MIN)), greaterThan(unshadowed_lighting.specular, vec3(FLT_MIN)));
	if (luminance(unshadowed_lighting.diffuse) > 0.0) {
		uvec2 packed_ratio = uvec2(pack_ratio(diffuse_ratio), pack_ratio(specular_ratio));
		imageStore(ratio_output, pixel, uvec4(packed_ratio, 0, 0));
		if (any(notEqual(packed_ratio, uvec2(pack_ratio(vec3(1.0)))))) {
			atomicOr(shared_noisy, 1u);
		}
	} else {
		// These have no meaningful ratio.
		imageStore(ratio_output, pixel, uvec4(RATIO_NOT_LIT));
	}
#else
	lighting_store(lighting, pixel);
#endif
}

void main() {
	if (gl_LocalInvocationIndex == 0) {
		shared_visible_lights[0] = 0;
		shared_visible_lights[1] = 0;
#ifdef USE_DENOISER
		shared_noisy = 0;
#endif
	}
	memoryBarrierShared();
	barrier();

	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	ivec2 tile = ivec2(gl_WorkGroupID.xy);
	if (all(lessThan(pixel, params.screen_size))) {
		shade_pixel(pixel, tile);
	}

	memoryBarrierShared();
	barrier();
	if (gl_LocalInvocationIndex == 0) {
		imageStore(visible_lights, ivec3(tile, 0), uvec4(shared_visible_lights[0]));
		imageStore(visible_lights, ivec3(tile, 1), uvec4(shared_visible_lights[1]));
#ifdef USE_DENOISER
		imageStore(noisy_tiles, tile, uvec4(shared_noisy));
#endif
	}
}

#endif // MODE_LIGHTING
