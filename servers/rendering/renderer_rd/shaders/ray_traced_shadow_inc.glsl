// Requires `ray_traced_shadow_scene` to be defined.

// Rays only hit faces that are visible from the light. Front faces are counter-clockwise for rays, while they are clockwise when
// rasterizing, so rays that go away from the light must cull front faces to hit the ones that would be drawn in a shadow map.
uint get_shadow_ray_flags(bool from_light, bool reverse_cull) {
	return gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT | (from_light != reverse_cull ? gl_RayFlagsCullFrontFacingTrianglesEXT : gl_RayFlagsCullBackFacingTrianglesEXT);
}

// Returns whether something blocks the light. `ray` goes from the surface to the light, and `end` is the relative position at which it ends.
bool trace_shadow_ray(vec3 origin, vec3 ray, float end, bool reverse_cull) {
	rayQueryEXT query;
	rayQueryInitializeEXT(query, ray_traced_shadow_scene, get_shadow_ray_flags(false, reverse_cull) | gl_RayFlagsTerminateOnFirstHitEXT, 0xFF, origin, 0.0, ray, end);
	rayQueryProceedEXT(query);
	return rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// Returns the distance from the surface to the shadow caster that is closest to the light, relative to the length of the ray, or 0.0
// if there is none. This is the same information that a shadow map stores. The parameters are the same as above.
float trace_shadow_caster_distance(vec3 origin, vec3 ray, float end, bool reverse_cull) {
	rayQueryEXT query;
	rayQueryInitializeEXT(query, ray_traced_shadow_scene, get_shadow_ray_flags(true, reverse_cull), 0xFF, origin + ray, 1.0 - end, -ray, 1.0);
	rayQueryProceedEXT(query);
	if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
		return 0.0;
	}
	return 1.0 - rayQueryGetIntersectionTEXT(query, true);
}

// Same distance as shadow maps, so that shadows are not affected by geometry around the light.
float get_shadow_ray_end(float ray_length, float light_inv_radius) {
	return 1.0 - min(0.005 / (light_inv_radius * ray_length), 0.5);
}

// Tangent and bitangent of the disk that represents the light, as seen from the surface.
mat2x3 get_shadow_ray_disk(vec3 direction) {
	vec3 v0 = abs(direction.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
	vec3 tangent = normalize(cross(v0, direction));
	return mat2x3(tangent, cross(tangent, direction));
}
