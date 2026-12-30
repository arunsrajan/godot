#[compute]

#version 450

#VERSION_DEFINES

// Stochastic direct lighting.
//
// Rather than shading every light in the cluster, a fixed number of lights is importance sampled for each pixel and
// only those are shaded. The estimate is unbiased: its average over many frames converges to the result of the light
// loops in the scene shader. The BRDF here must be kept in sync with `light_compute()` in `scene_forward_lights_inc.glsl`.
//
// The material color is not known at this point, so lighting is stored without it and the scene shader applies it:
// - Diffuse:  RGB is Lambert diffuse light, A is the ratio between Burley and Lambert.
// - Specular: RGB is specular light without the Fresnel term, A is the interpolation factor between F0 and F90.
//
// When using the denoiser (`USE_DENOISER`), the light arriving from all lights is summed as well, which has no noise.
// It is stored as described above, and only the ratio between the stochastic estimate and this sum has to be denoised
// (see `stochastic_lighting_denoise.glsl`). As a result, the denoiser can't blur or delay any lighting detail other
// than what is only known by the stochastic estimate. For details on this technique, see
// "Combining Analytic Direct Illumination and Stochastic Shadows" by Heitz et al.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "../light_data_inc.glsl"

#define M_PI 3.14159265359
#define MAX_SAMPLES 8
#define HALF_MAX 65504.0
#define FLT_MIN 1e-12
#define ROUGHNESS_MIN 0.045 // Same as in `half_inc.glsl` when using full precision, which the Forward+ scene shader does.

// The random numbers are remapped each time a light is considered, which uses up their precision.
// Refresh them after this many lights.
#define RESEED_INTERVAL 16

#define SPOT_LIGHT_BIT 0x80000000u

#define FLAG_DEBUG_SAMPLES 1u

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;
layout(set = 0, binding = 1) uniform sampler2D normal_roughness_buffer;

layout(set = 0, binding = 2, std430) restrict readonly buffer OmniLights {
	LightData data[];
}
omni_lights;

layout(set = 0, binding = 3, std430) restrict readonly buffer SpotLights {
	LightData data[];
}
spot_lights;

layout(set = 0, binding = 4, std430) restrict readonly buffer ClusterBuffer {
	uint data[];
}
cluster_buffer;

layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D diffuse_output;
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D specular_output;

#ifdef USE_DENOISER
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D diffuse_ratio_output;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D specular_ratio_output;
#endif

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;

	ivec2 screen_size;
	uint cluster_shift;
	uint cluster_width;

	uint cluster_type_size;
	uint max_cluster_element_count_div_32;
	uint first_omni_light;
	uint first_spot_light;

	float z_far;
	uint sample_count;
	uint frame_and_flags; // Flags are in the lower 8 bits.
	uint pad;
}
params;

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

#ifdef USE_DENOISER
Lighting total_lighting = Lighting(vec3(0.0), 0.0, vec3(0.0), 0.0);
#endif

uint light_count = 0;
uint random_state;
float weight_sum = 0.0;
uint selected_light[MAX_SAMPLES];
float selected_weight[MAX_SAMPLES];
float selected_random[MAX_SAMPLES];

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

// Approximates the contribution of a light. This only affects noise, as long as it's not zero for any light that contributes.
float light_sample_get_weight(LightSample light_sample, Surface surface) {
	float NdotL = clamp(light_sample.size + dot(surface.normal, light_sample.direction), 0.0, 1.0);
	float radiance = luminance(light_sample.radiance);
	if (NdotL * radiance <= 0.0) {
		return 0.0;
	}

	vec3 H = normalize(surface.view + light_sample.direction);
	float NdotH = clamp(light_sample.size + dot(surface.normal, H), 0.0, 1.0);
	float alpha = surface.roughness * surface.roughness;

	// F0 is not known, so assume a value between dielectrics and metals. 0.25 approximates the visibility term.
	const float specular_scale = 0.25 * 0.2;
	return radiance * NdotL * (1.0 / M_PI + D_GGX(NdotH, alpha) * specular_scale * light_sample.specular_amount);
}

void consider_light(uint light_id, LightSample light_sample, Surface surface) {
	float weight = light_sample_get_weight(light_sample, surface);
	if (weight <= 0.0) {
		return;
	}

#ifdef USE_DENOISER
	lighting_add(total_lighting, light_sample, surface, 1.0);
#endif

	weight_sum += weight;
	light_count++;
	bool reseed = (light_count % RESEED_INTERVAL) == 0;

	float probability = weight / weight_sum;
	for (uint i = 0; i < params.sample_count; i++) {
		float random = selected_random[i];
		if (reseed) {
			random_state = hash_pcg(random_state);
			random = fract(random + uint_to_unorm(random_state));
		}

		// Weighted reservoir sampling. The random number is remapped to be uniform again, so only one is needed per sample.
		if (random < probability) {
			selected_light[i] = light_id;
			selected_weight[i] = weight;
			random /= probability;
		} else {
			random = (random - probability) / (1.0 - probability);
		}
		selected_random[i] = clamp(random, 0.0, 0.99999994);
	}
}

void cluster_get_item_range(uint p_offset, out uint item_min, out uint item_max, out uint item_from, out uint item_to) {
	uint item_min_max = cluster_buffer.data[p_offset];
	item_min = item_min_max & 0xFFFFu;
	item_max = item_min_max >> 16;

	item_from = item_min >> 5;
	item_to = (item_max == 0) ? 0 : ((item_max - 1) >> 5) + 1; //side effect of how it is stored, as item_max 0 means no elements
}

uint cluster_get_range_clip_mask(uint i, uint z_min, uint z_max) {
	int local_min = clamp(int(z_min) - int(i) * 32, 0, 31);
	int mask_width = min(int(z_max) - int(z_min), 32 - local_min);
	return bitfieldInsert(uint(0), uint(0xFFFFFFFF), local_min, mask_width);
}

void consider_cluster_lights(uint cluster_offset, uint cluster_z, uint first_light, bool is_spot, Surface surface) {
	uint item_min;
	uint item_max;
	uint item_from;
	uint item_to;

	cluster_get_item_range(cluster_offset + params.max_cluster_element_count_div_32 + cluster_z, item_min, item_max, item_from, item_to);

	// Lights that don't use stochastic lighting are stored first, skip them.
	uint first_item = first_light >> 5;
	item_from = max(item_from, first_item);

	for (uint i = item_from; i < item_to; i++) {
		uint mask = cluster_buffer.data[cluster_offset + i];
		mask &= cluster_get_range_clip_mask(i, item_min, item_max);
		if (i == first_item) {
			mask &= 0xFFFFFFFFu << (first_light & 31u);
		}

		while (mask != 0) {
			uint bit = findMSB(mask);
			mask &= ~(1u << bit);

			uint light_index = 32 * i + bit;
			if (is_spot) {
				consider_light(light_index | SPOT_LIGHT_BIT, light_sample_get(spot_lights.data[light_index], true, surface.position), surface);
			} else {
				consider_light(light_index, light_sample_get(omni_lights.data[light_index], false, surface.position), surface);
			}
		}
	}
}

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}

	float depth = texelFetch(depth_buffer, pixel, 0).r;
	if (depth == 0.0) { // Reverse-Z, there is no geometry here.
		imageStore(diffuse_output, pixel, vec4(0.0));
		imageStore(specular_output, pixel, vec4(0.0));
#ifdef USE_DENOISER
		imageStore(diffuse_ratio_output, pixel, vec4(0.0));
		imageStore(specular_ratio_output, pixel, vec4(0.0));
#endif
		return;
	}

	vec4 position = params.inv_projection * vec4((vec2(pixel) + 0.5) / vec2(params.screen_size) * 2.0 - 1.0, depth, 1.0);
	vec4 normal_roughness = texelFetch(normal_roughness_buffer, pixel, 0);

	Surface surface;
	surface.position = position.xyz / position.w;
	surface.normal = normalize(normal_roughness.xyz * 2.0 - 1.0);
	surface.view = -normalize(surface.position);
	// The upper half of the range is used by dynamic objects.
	surface.roughness = (normal_roughness.w > 0.5 ? 1.0 - normal_roughness.w : normal_roughness.w) / (127.0 / 255.0);
	surface.NdotV = max(dot(surface.normal, surface.view), 1e-4);

	surface.diffuse_roughness = surface.roughness;
	surface.roughness = clamp(surface.roughness, ROUGHNESS_MIN, 1.0);

	// Offset a low-discrepancy sequence by interleaved gradient noise,
	// so samples are well distributed both between neighboring pixels and over time.
	uint frame = params.frame_and_flags >> 8u;
	random_state = hash_pcg(uint(pixel.x) + hash_pcg(uint(pixel.y) + hash_pcg(frame)));
	float noise = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))));
	for (uint i = 0; i < params.sample_count; i++) {
		// 2^32 divided by the golden ratio.
		selected_random[i] = min(fract(noise + uint_to_unorm((frame * params.sample_count + i) * 2654435769u)), 0.99999994);
		selected_light[i] = 0;
		selected_weight[i] = 0.0;
	}

	uvec2 cluster_pos = uvec2(pixel) >> params.cluster_shift;
	uint cluster_offset = (params.cluster_width * cluster_pos.y + cluster_pos.x) * (params.max_cluster_element_count_div_32 + 32);
	uint cluster_z = uint(clamp((-surface.position.z / params.z_far) * 32.0, 0.0, 31.0));

	consider_cluster_lights(cluster_offset, cluster_z, params.first_omni_light, false, surface);
	consider_cluster_lights(cluster_offset + params.cluster_type_size, cluster_z, params.first_spot_light, true, surface);

	Lighting lighting = Lighting(vec3(0.0), 0.0, vec3(0.0), 0.0);

	bool debug_samples = bool(params.frame_and_flags & FLAG_DEBUG_SAMPLES);
	vec3 debug_color = vec3(0.0);

	if (weight_sum > 0.0) {
		for (uint i = 0; i < params.sample_count; i++) {
			uint light_index = selected_light[i] & ~SPOT_LIGHT_BIT;
			bool is_spot = bool(selected_light[i] & SPOT_LIGHT_BIT);

			LightSample light_sample;
			if (is_spot) {
				light_sample = light_sample_get(spot_lights.data[light_index], true, surface.position);
			} else {
				light_sample = light_sample_get(omni_lights.data[light_index], false, surface.position);
			}

			// Divide by the probability of having selected this light.
			lighting_add(lighting, light_sample, surface, weight_sum / (selected_weight[i] * float(params.sample_count)));

			if (debug_samples) {
				uint color_hash = hash_pcg(selected_light[i] + 1u);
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
	lighting_store(total_lighting, pixel);

	vec3 diffuse_ratio = mix(vec3(1.0), lighting.diffuse / max(total_lighting.diffuse, vec3(FLT_MIN)), greaterThan(total_lighting.diffuse, vec3(FLT_MIN)));
	vec3 specular_ratio = mix(vec3(1.0), lighting.specular / max(total_lighting.specular, vec3(FLT_MIN)), greaterThan(total_lighting.specular, vec3(FLT_MIN)));
	// Pixels that are not lit have no meaningful ratio, so the denoiser must ignore them.
	imageStore(diffuse_ratio_output, pixel, vec4(min(diffuse_ratio, vec3(HALF_MAX)), weight_sum > 0.0 ? 1.0 : 0.0));
	imageStore(specular_ratio_output, pixel, vec4(min(specular_ratio, vec3(HALF_MAX)), 0.0));
#else
	lighting_store(lighting, pixel);
#endif
}
